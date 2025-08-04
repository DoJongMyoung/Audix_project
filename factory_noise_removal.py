import pickle
import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub
from pathlib import Path
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from scipy.signal import butter, filtfilt
import soundfile as sf  # librosa.output.write_wav 대신 사용
import warnings
warnings.filterwarnings('ignore')

# 설정
SAMPLE_RATE = 16000
YAMNET_MODEL = None

def load_yamnet():
    """YAMNet 모델 로드"""
    global YAMNET_MODEL
    if YAMNET_MODEL is None:
        print("🔄 YAMNet 모델 로딩 중...")
        YAMNET_MODEL = hub.load('https://tfhub.dev/google/yamnet/1')
        print("✅ YAMNet 모델 로드 완료")
    return YAMNET_MODEL

def extract_features(audio_path):
    """오디오 파일에서 YAMNet 임베딩 추출"""
    try:
        waveform, _ = librosa.load(audio_path, sr=SAMPLE_RATE)
        waveform = waveform.astype(np.float32)

        yamnet = load_yamnet()
        scores, embeddings, spectrogram = yamnet(waveform)
        mean_embedding = tf.reduce_mean(embeddings, axis=0).numpy()

        return mean_embedding

    except Exception as e:
        print(f"❌ 특성 추출 실패 ({audio_path}): {e}")
        return None

def simple_noise_removal(mixed_audio, reduction_factor=0.7):
    """간단한 노이즈 제거 - 저주파 대역 감소"""
    try:
        # STFT 계산
        stft_mixed = librosa.stft(mixed_audio, n_fft=2048, hop_length=512)
        magnitude = np.abs(stft_mixed)
        phase = np.angle(stft_mixed)

        # 저주파 대역 (공장 소음 주로 위치) 감소
        freq_bins = magnitude.shape[0]
        low_freq_cutoff = int(freq_bins * 0.3)  # 하위 30% 주파수 대역

        # 저주파 영역의 크기를 줄임
        magnitude[:low_freq_cutoff, :] *= reduction_factor

        # 복원
        enhanced_stft = magnitude * np.exp(1j * phase)
        enhanced_audio = librosa.istft(enhanced_stft, hop_length=512)

        return enhanced_audio

    except Exception as e:
        print(f"❌ 노이즈 제거 실패: {e}")
        return mixed_audio  # 실패 시 원본 반환

def extract_features_from_audio_data(audio_data):
    """오디오 데이터에서 직접 특성 추출 (파일 저장 없이)"""
    try:
        waveform = audio_data.astype(np.float32)
        yamnet = load_yamnet()
        scores, embeddings, spectrogram = yamnet(waveform)
        mean_embedding = tf.reduce_mean(embeddings, axis=0).numpy()
        return mean_embedding
    except Exception as e:
        print(f"❌ 오디오 데이터 특성 추출 실패: {e}")
        return None

def energy_based_detection(audio, threshold=0.008):
    """에너지 기반 무음 감지 - 임계값 조정"""
    try:
        # RMS 에너지 계산
        rms_energy = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
        avg_energy = np.mean(rms_energy)

        # 추가: 스펙트럴 중심 계산 (고주파 성분 확인)
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=SAMPLE_RATE)[0]
        avg_spectral_centroid = np.mean(spectral_centroids)

        # 에너지와 스펙트럴 중심 둘 다 고려
        is_silent = (avg_energy < threshold) and (avg_spectral_centroid < 2000)

        return is_silent, avg_energy, avg_spectral_centroid

    except Exception as e:
        print(f"❌ 에너지 분석 실패: {e}")
        return False, 0, 0

def create_simple_noise_removal_dataset():
    """간단한 노이즈 제거 기반 데이터셋 생성"""

    print("🎵 간단한 노이즈 제거 방식으로 데이터셋 생성...")

    processed_embeddings = []
    processed_labels = []

    # 1. 기존 clean 공장배경음 처리
    print("\n📦 1단계: Clean 공장배경음 처리...")
    try:
        with open('all_embeddings.pkl', 'rb') as f:
            clean_data = pickle.load(f)

        clean_embeddings = clean_data['embeddings']
        clean_labels = clean_data['labels']
        clean_filenames = clean_data['filenames']

        # 공장배경음만 추출 (라벨 4)
        factory_mask = np.array(clean_labels) == 4
        factory_filenames = [clean_filenames[i] for i in range(len(clean_filenames)) if factory_mask[i]]

        print(f"   📄 공장배경음 파일: {len(factory_filenames)}개")

        # 공장배경음 파일들 처리
        factory_count = 0
        for i, filename in enumerate(factory_filenames[:30]):  # 처음 30개만 처리
            # 가능한 파일 경로들
            possible_paths = [
                os.path.join(r"C:\Users\djm34\OneDrive\바탕 화면\환경소리_data\공장배경음", filename),
                filename  # 절대 경로인 경우
            ]

            file_found = False
            for path in possible_paths:
                if os.path.exists(path):
                    try:
                        print(f"   🔧 공장음 처리: {Path(path).name}")

                        # 공장배경음 로드
                        factory_audio, _ = librosa.load(path, sr=SAMPLE_RATE)

                        # 같은 노이즈 제거 처리 적용
                        enhanced_audio = simple_noise_removal(factory_audio, reduction_factor=0.5)

                        # 에너지 기반 분류
                        is_silent, energy, spectral_centroid = energy_based_detection(enhanced_audio, threshold=0.015)

                        # 특성 추출
                        embedding = extract_features_from_audio_data(enhanced_audio)

                        if embedding is not None:
                            processed_embeddings.append(embedding)
                            # 공장배경음은 항상 "정상"으로 라벨링
                            processed_labels.append('factory_only')
                            factory_count += 1
                            print(f"      ✅ 정상 추가 (에너지: {energy:.4f})")

                        file_found = True
                        break

                    except Exception as e:
                        print(f"      ❌ 처리 실패: {e}")
                        continue

            if not file_found and i < 5:  # 처음 5개는 경고 표시
                print(f"   ⚠️ 파일 없음: {filename}")

        print(f"   📊 공장배경음 처리 완료: {factory_count}개")

    except Exception as e:
        print(f"❌ Clean 데이터 로드 실패: {e}")

    # 2. 혼합 오디오 처리 (기존 코드)
    print("\n📦 2단계: 혼합 오디오 처리...")

    # 혼합 오디오 폴더
    mixed_folder = r"C:\Users\djm34\OneDrive\바탕 화면\mixed_output"

    if not os.path.exists(mixed_folder):
        print(f"❌ 혼합 오디오 폴더 없음: {mixed_folder}")
        return None, None

    audio_extensions = ['.wav', '.mp3']

    for audio_file in Path(mixed_folder).iterdir():
        if audio_file.suffix.lower() in audio_extensions:
            print(f"   🔧 처리 중: {audio_file.name}")

            try:
                # 원본 혼합 오디오 로드
                mixed_audio, _ = librosa.load(str(audio_file), sr=SAMPLE_RATE)

                # 간단한 노이즈 제거 적용
                enhanced_audio = simple_noise_removal(mixed_audio, reduction_factor=0.5)

                # 에너지 기반 분류
                is_silent, energy, spectral_centroid = energy_based_detection(enhanced_audio, threshold=0.015)

                if is_silent:
                    label = 'factory_only'
                    print(f"      ✅ 공장음만 (에너지: {energy:.4f})")
                else:
                    # 파일명에서 비상음 타입 추출
                    if '_with_scream' in audio_file.name:
                        label = 'emergency_scream'
                    elif '_with_fire' in audio_file.name:
                        label = 'emergency_fire'
                    elif '_with_spark' in audio_file.name:
                        label = 'emergency_spark'
                    elif '_with_gas' in audio_file.name:
                        label = 'emergency_gas'
                    else:
                        label = 'emergency_unknown'

                    print(f"      🚨 비상음 감지: {label} (에너지: {energy:.4f})")

                # 향상된 오디오에서 직접 특성 추출
                embedding = extract_features_from_audio_data(enhanced_audio)

                if embedding is not None:
                    processed_embeddings.append(embedding)
                    processed_labels.append(label)

            except Exception as e:
                print(f"      ❌ 처리 실패: {e}")
                continue

    print(f"\n📊 전체 처리 결과:")
    print(f"   총 처리된 파일: {len(processed_embeddings)}개")

    # 라벨 분포 확인
    from collections import Counter
    label_counts = Counter(processed_labels)
    for label, count in label_counts.items():
        print(f"   {label}: {count}개")

    return np.array(processed_embeddings), np.array(processed_labels)

def train_noise_removed_models(embeddings, labels):
    """노이즈 제거 기반 모델 학습"""

    print(f"\n🤖 노이즈 제거 기반 모델 학습...")

    # 이진 분류로 변환 (공장음만 vs 비상음)
    binary_labels = ['normal' if 'factory' in label else 'emergency' for label in labels]

    print(f"   정상 (공장음만): {binary_labels.count('normal')}개")
    print(f"   이상 (비상음): {binary_labels.count('emergency')}개")

    # 라벨 인코딩
    label_map = {'normal': 0, 'emergency': 1}
    y = np.array([label_map[label] for label in binary_labels])

    # 훈련/테스트 분할
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, y, test_size=0.2, random_state=42, stratify=y
    )

    # 모델 정의
    models = {
        'noise_removed_logistic': LogisticRegression(
            random_state=42,
            class_weight='balanced',
            max_iter=1000
        ),
        'noise_removed_rf': RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight='balanced'
        )
    }

    trained_models = {}

    for model_name, model in models.items():
        print(f"\n🔧 {model_name} 학습 중...")

        # 학습
        model.fit(X_train, y_train)

        # 예측
        y_pred = model.predict(X_test)
        accuracy = np.mean(y_pred == y_test)

        print(f"   ✅ 테스트 정확도: {accuracy:.4f}")

        # 상세 리포트
        try:
            report = classification_report(
                y_test, y_pred,
                target_names=['정상(공장음만)', '비상상황'],
                output_dict=True,
                zero_division=0
            )

            if '0' in report and '1' in report:
                print(f"   📊 정상 - P: {report['0']['precision']:.3f}, R: {report['0']['recall']:.3f}")
                print(f"   🚨 비상 - P: {report['1']['precision']:.3f}, R: {report['1']['recall']:.3f}")
        except Exception as e:
            print(f"   ⚠️ 리포트 생성 실패: {e}")

        trained_models[model_name] = model

    return trained_models

def main():
    print("🎯 공장 노이즈 제거 기반 비상상황 감지")
    print("="*60)
    print("💡 아이디어: 혼합 오디오에서 공장음을 제거하고 남은 소리로 판단")
    print()

    # 데이터 생성
    embeddings, labels = create_simple_noise_removal_dataset()

    if embeddings is None or len(embeddings) == 0:
        print("❌ 데이터 생성 실패")
        return

    # 모델 학습
    models = train_noise_removed_models(embeddings, labels)

    # 모델 저장
    save_data = {
        'models': models,
        'approach': 'factory_noise_removal',
        'label_map': {'normal': 0, 'emergency': 1},
        'training_info': {
            'total_samples': len(embeddings),
            'method': 'spectral_subtraction + energy_detection'
        }
    }

    with open('noise_removed_models.pkl', 'wb') as f:
        pickle.dump(save_data, f)

    print(f"\n💾 모델 저장 완료: noise_removed_models.pkl")
    print("🎉 공장 노이즈 제거 기반 학습 완료!")

if __name__ == "__main__":
    main()
