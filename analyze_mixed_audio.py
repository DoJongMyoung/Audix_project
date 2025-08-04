import numpy as np
import librosa
import pickle
import tensorflow as tf
import tensorflow_hub as hub
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# -------------------------
# 설정
# -------------------------
YAMNET_HUB_URL = 'https://tfhub.dev/google/yamnet/1'
SAMPLE_RATE = 16000

# 클래스 매핑
IDX_TO_CLASS = {
    0: "비명",
    1: "스파크",
    2: "화재",
    3: "가스누출",
    4: "공장배경음"
}

class MixedAudioAnalyzer:
    def __init__(self, model_path='best_models_for_inference.pkl'):
        print("🔄 섞인 오디오 분석기 초기화 중...")

        # YAMNet 모델 로드
        print("📥 YAMNet 모델 로드 중...")
        self.yamnet_model = hub.load(YAMNET_HUB_URL)
        print("✅ YAMNet 모델 로드 완료!")

        # 분류 모델들 로드
        print("📥 분류 모델들 로드 중...")
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)

            self.models = model_data['models']
            self.scaler = model_data['scaler']
            print(f"✅ 분류 모델 {len(self.models)}개 로드 완료!")

        except FileNotFoundError:
            print(f"❌ 모델 파일 {model_path}를 찾을 수 없습니다!")
            raise

    def analyze_single_file(self, file_path):
        """단일 오디오 파일 분석 (0.96초 윈도우로 분할)"""
        try:
            # 오디오 로드
            waveform, sr = librosa.load(file_path, sr=SAMPLE_RATE)
            waveform = waveform.astype(np.float32)

            # 0.96초 윈도우로 분할 (학습 시와 동일한 방식)
            window_samples = int(SAMPLE_RATE * 0.96)  # 0.96초 = 15360 샘플
            hop_samples = int(SAMPLE_RATE * 0.48)     # 50% 오버랩

            windows = []
            embeddings_list = []
            window_predictions = []  # 윈도우별 예측 저장

            # 윈도우 단위로 분할하여 처리
            for start in range(0, len(waveform) - window_samples + 1, hop_samples):
                end = start + window_samples
                window = waveform[start:end]

                # YAMNet으로 임베딩 추출
                scores, embeddings, spectrogram = self.yamnet_model(window)

                # 평균 임베딩 계산 (해당 윈도우의)
                mean_embedding = tf.reduce_mean(embeddings, axis=0).numpy()
                embeddings_list.append(mean_embedding)

                # 윈도우별 예측도 저장
                scaled_embedding = self.scaler.transform([mean_embedding])
                window_pred = {}
                for model_name, model in self.models.items():
                    pred_proba = model.predict_proba(scaled_embedding)[0]
                    pred_class = model.predict(scaled_embedding)[0]
                    window_pred[model_name] = {
                        'class': IDX_TO_CLASS[pred_class],
                        'probabilities': {IDX_TO_CLASS[i]: float(prob) for i, prob in enumerate(pred_proba)}
                    }

                window_predictions.append({
                    'start': start/SAMPLE_RATE,
                    'end': end/SAMPLE_RATE,
                    'predictions': window_pred
                })
                windows.append({'start': start/SAMPLE_RATE, 'end': end/SAMPLE_RATE})

            if not embeddings_list:
                print(f"⚠️ 윈도우를 생성할 수 없습니다: {file_path}")
                return None

            # 모든 윈도우의 평균 임베딩 계산
            final_embedding = np.mean(embeddings_list, axis=0)

            # 스케일링
            scaled_embedding = self.scaler.transform([final_embedding])

            # 각 모델로 예측
            predictions = {}
            for model_name, model in self.models.items():
                pred_proba = model.predict_proba(scaled_embedding)[0]
                pred_class = model.predict(scaled_embedding)[0]

                predictions[model_name] = {
                    'class': IDX_TO_CLASS[pred_class],
                    'confidence': float(pred_proba[pred_class]),
                    'probabilities': {IDX_TO_CLASS[i]: float(prob) for i, prob in enumerate(pred_proba)}
                }

            # 윈도우별 분석 정보 추가
            predictions['analysis_info'] = {
                'total_windows': len(windows),
                'window_size': 0.96,
                'hop_size': 0.48,
                'total_duration': len(waveform) / SAMPLE_RATE,
                'window_predictions': window_predictions  # 윈도우별 상세 예측 추가
            }

            return predictions

        except Exception as e:
            print(f"❌ 파일 분석 오류 ({file_path}): {e}")
            return None

    def analyze_mixed_folder(self, folder_path):
        """섞인 오디오 폴더 전체 분석"""
        folder = Path(folder_path)
        if not folder.exists():
            print(f"❌ 폴더가 존재하지 않습니다: {folder_path}")
            return

        audio_extensions = ['.wav', '.mp3', '.flac', '.m4a']
        audio_files = []

        for ext in audio_extensions:
            audio_files.extend(folder.glob(f'*{ext}'))

        if not audio_files:
            print(f"❌ 오디오 파일을 찾을 수 없습니다: {folder_path}")
            return

        print(f"\n🎵 총 {len(audio_files)}개 파일 분석 시작...")
        print("="*80)

        results = []

        for i, file_path in enumerate(sorted(audio_files), 1):
            print(f"\n📂 [{i}/{len(audio_files)}] {file_path.name}")
            print("-" * 60)

            predictions = self.analyze_single_file(str(file_path))

            if predictions:
                # 파일명에서 예상 내용 추출
                filename = file_path.stem.lower()
                expected_content = self.guess_content_from_filename(filename)

                print(f"📋 파일명 기반 예상 내용: {expected_content}")
                print()

                # 각 모델별 결과
                for model_name, result in predictions.items():
                    if model_name == 'analysis_info':  # analysis_info는 건너뛰기
                        continue

                    print(f"🤖 {model_name.replace('_', ' ').title()}:")
                    print(f"   최종 예측: {result['class']} (신뢰도: {result['confidence']:.3f})")

                    # 모든 클래스별 확률 표시
                    print(f"   세부 확률:")
                    for class_name, prob in result['probabilities'].items():
                        indicator = "👈" if class_name == result['class'] else "  "
                        print(f"     {class_name}: {prob:.3f} {indicator}")
                    print()

                # 분석 정보 표시
                if 'analysis_info' in predictions:
                    info = predictions['analysis_info']
                    print(f"📊 분석 정보:")
                    print(f"   총 윈도우 수: {info['total_windows']}개")
                    print(f"   윈도우 크기: {info['window_size']}초")
                    print(f"   전체 길이: {info['total_duration']:.1f}초")
                    print()

                # 윈도우별 세부 분석 (처음 몇 개 파일만)
                if i <= 3:  # 처음 3개 파일만 윈도우별 분석 표시
                    self.analyze_window_details(predictions, expected_content)

                # 종합 분석
                self.analyze_consensus(predictions, expected_content)

                # 결과 저장
                results.append({
                    'filename': file_path.name,
                    'expected_content': expected_content,
                    'predictions': predictions
                })

        # 전체 통계 분석
        self.analyze_overall_statistics(results)

        return results

    def analyze_window_details(self, predictions, expected_content):
        """윈도우별 세부 분석 - 스파크 등 비상상황이 어느 구간에서 감지되는지 확인"""
        if 'analysis_info' not in predictions or 'window_predictions' not in predictions['analysis_info']:
            return

        window_predictions = predictions['analysis_info']['window_predictions']
        print(f"🔍 윈도우별 세부 분석 (예상: {expected_content}):")
        print("-" * 50)

        # 각 윈도우에서 비상상황이 감지되는지 확인
        emergency_windows = []

        for i, window_data in enumerate(window_predictions):
            start_time = window_data['start']
            end_time = window_data['end']

            print(f"⏱️  윈도우 {i+1} ({start_time:.1f}s - {end_time:.1f}s):")

            # 각 모델별로 이 윈도우에서의 예측 확인
            window_emergency_detected = False
            for model_name, model_pred in window_data['predictions'].items():
                probs = model_pred['probabilities']
                predicted_class = model_pred['class']

                # 비상상황 확률들 확인
                emergency_probs = {
                    '비명': probs.get('비명', 0),
                    '스파크': probs.get('스파크', 0),
                    '화재': probs.get('화재', 0),
                    '가스누출': probs.get('가스누출', 0)
                }

                max_emergency = max(emergency_probs.items(), key=lambda x: x[1])
                max_emergency_type, max_emergency_prob = max_emergency

                # 임계값 확인 (매우 낮은 기준)
                is_emergency = max_emergency_prob >= 0.01 or predicted_class != '공장배경음'

                if is_emergency:
                    window_emergency_detected = True
                    status = "🚨"
                else:
                    status = "✅"

                print(f"     {status} {model_name}: {predicted_class} | 최고 비상: {max_emergency_type}({max_emergency_prob:.3f})")

            if window_emergency_detected:
                emergency_windows.append(i+1)

            print()

        # 요약
        total_windows = len(window_predictions)
        emergency_count = len(emergency_windows)

        print(f"📊 윈도우 분석 요약:")
        print(f"   전체 윈도우: {total_windows}개")
        print(f"   비상상황 감지 윈도우: {emergency_count}개 ({emergency_windows})")
        print(f"   비상상황 비율: {emergency_count/total_windows*100:.1f}%")

        if expected_content in ['스파크', '화재', '가스누출', '비명']:
            if emergency_count > 0:
                print(f"   ✅ 예상한 '{expected_content}' 일부 구간에서 감지됨")
            else:
                print(f"   ❌ 예상한 '{expected_content}' 전혀 감지되지 않음")

        print()

    def guess_content_from_filename(self, filename):
        """파일명에서 내용 추정"""
        if 'fire' in filename or '화재' in filename:
            return '화재'
        elif 'scream' in filename or '비명' in filename:
            return '비명'
        elif 'spark' in filename or '스파크' in filename:
            return '스파크'
        elif 'gas' in filename or '가스' in filename:
            return '가스누출'
        elif 'factory' in filename or '공장' in filename or 'background' in filename:
            return '공장배경음'
        elif 'mix' in filename or '섞인' in filename:
            return '섞인소리'
        else:
            return '알 수 없음'

    def analyze_consensus(self, predictions, expected_content):
        """예측 합의 분석"""
        print(f"🔍 종합 분석:")

        # analysis_info 제외하고 실제 모델 예측만 사용
        model_predictions = {k: v for k, v in predictions.items() if k != 'analysis_info'}

        # 다수결
        votes = [result['class'] for result in model_predictions.values()]
        from collections import Counter
        vote_counts = Counter(votes)
        consensus = vote_counts.most_common(1)[0][0]
        consensus_count = vote_counts.most_common(1)[0][1]

        print(f"   다수결: {consensus} ({consensus_count}/{len(model_predictions)}표)")

        # 평균 신뢰도 계산
        class_confidences = {}
        for result in model_predictions.values():
            for class_name, prob in result['probabilities'].items():
                if class_name not in class_confidences:
                    class_confidences[class_name] = []
                class_confidences[class_name].append(prob)

        avg_confidences = {k: np.mean(v) for k, v in class_confidences.items()}
        sorted_avg = sorted(avg_confidences.items(), key=lambda x: x[1], reverse=True)

        print(f"   평균 신뢰도 순위:")
        for i, (class_name, avg_conf) in enumerate(sorted_avg, 1):
            indicator = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}위"
            print(f"     {indicator} {class_name}: {avg_conf:.3f}")

        # 기대값과 비교
        if expected_content != '알 수 없음' and expected_content != '섞인소리':
            is_correct = consensus == expected_content
            status = "✅ 정확" if is_correct else "❌ 불일치"
            print(f"   예상 vs 실제: {expected_content} vs {consensus} {status}")

        print()

    def analyze_overall_statistics(self, results):
        """전체 통계 분석"""
        print("\n" + "="*80)
        print("📊 전체 분석 통계")
        print("="*80)

        # 모델별 성능
        model_accuracy = {}
        for model_name in self.models.keys():
            correct = 0
            total = 0
            for result in results:
                if result['expected_content'] not in ['알 수 없음', '섞인소리']:
                    total += 1
                    predicted = result['predictions'][model_name]['class']
                    if predicted == result['expected_content']:
                        correct += 1
            if total > 0:
                model_accuracy[model_name] = correct / total

        print("\n🎯 모델별 정확도:")
        for model_name, accuracy in sorted(model_accuracy.items(), key=lambda x: x[1], reverse=True):
            print(f"   {model_name.replace('_', ' ').title()}: {accuracy:.3f} ({accuracy*100:.1f}%)")

        # 클래스별 신뢰도 분포
        print(f"\n📈 클래스별 평균 신뢰도:")
        all_class_probs = {class_name: [] for class_name in IDX_TO_CLASS.values()}

        for result in results:
            for model_name, model_predictions in result['predictions'].items():
                if model_name == 'analysis_info':  # analysis_info 제외
                    continue
                for class_name, prob in model_predictions['probabilities'].items():
                    all_class_probs[class_name].append(prob)

        for class_name in IDX_TO_CLASS.values():
            probs = all_class_probs[class_name]
            if probs:
                avg = np.mean(probs)
                std = np.std(probs)
                print(f"   {class_name}: {avg:.3f} ± {std:.3f}")

        # 임계값 추천
        print(f"\n💡 임계값 추천 (섞인 소리 기준):")
        self.recommend_thresholds(results)

    def recommend_thresholds(self, results):
        """섞인 소리 분석 결과 기반 임계값 추천"""

        # 각 클래스별로 "정확히 맞춘" 경우의 신뢰도 분포 분석
        correct_confidences = {class_name: [] for class_name in IDX_TO_CLASS.values()}

        for result in results:
            expected = result['expected_content']
            if expected in IDX_TO_CLASS.values():
                for model_predictions in result['predictions'].values():
                    if model_predictions['class'] == expected:
                        correct_confidences[expected].append(model_predictions['confidence'])

        print("   (정확한 예측 시 신뢰도 기반)")
        for class_name in ['화재', '가스누출', '비명', '스파크']:
            confidences = correct_confidences[class_name]
            if confidences:
                min_conf = min(confidences)
                mean_conf = np.mean(confidences)
                recommended_threshold = max(0.3, min_conf * 0.8)  # 최소값의 80% 또는 0.3 중 큰 값
                print(f"     {class_name}: {recommended_threshold:.2f} (정확한 예측 범위: {min_conf:.2f}-{max(confidences):.2f})")
            else:
                print(f"     {class_name}: 0.35 (기본값 - 데이터 부족)")


def main():
    """메인 함수"""
    print("🎵 섞인 오디오 분석기")
    print("="*50)

    try:
        analyzer = MixedAudioAnalyzer()

        # 섞인 오디오 폴더 분석
        mixed_folder = r"C:\Users\djm34\OneDrive\바탕 화면\mixed_output"
        results = analyzer.analyze_mixed_folder(mixed_folder)

        if results:
            print(f"\n✅ 분석 완료! 총 {len(results)}개 파일 처리됨")

    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
