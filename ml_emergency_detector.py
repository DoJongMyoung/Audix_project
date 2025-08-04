import numpy as np
import librosa
import joblib
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import os
from pathlib import Path

class EmergencyDetectionModel:
    """실제 머신러닝 모델 기반 비상상황 감지기"""

    def __init__(self):
        self.sample_rate = 16000
        self.scaler = StandardScaler()
        self.models = {}
        self.feature_names = [
            'rms_energy', 'peak_amplitude', 'energy_variability',
            'spectral_centroid', 'spectral_bandwidth', 'onset_rate',
            'energy_sub_bass', 'energy_bass', 'energy_low_mid',
            'energy_mid', 'energy_high_mid', 'energy_high',
            'spectral_contrast_1'
        ]
        self.label_encoder = {
            'Factory Background': 0,
            'Fire': 1,
            'Spark': 2,
            'Gas Leak': 3,
            'Scream': 4
        }
        self.label_decoder = {v: k for k, v in self.label_encoder.items()}

    def extract_features(self, audio):
        """오디오에서 특징 추출"""

        if len(audio) == 0:
            raise ValueError("빈 오디오 파일")

        # 기본 통계
        rms_energy = np.sqrt(np.mean(audio**2))
        peak_amplitude = np.max(np.abs(audio))

        # 주파수 도메인 특징
        stft = librosa.stft(audio, n_fft=2048, hop_length=512)
        magnitude = np.abs(stft)

        # 스펙트럴 특징
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)[0])
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=self.sample_rate)[0])
        spectral_contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=self.sample_rate), axis=1)

        # 주파수 대역별 에너지
        freq_bins = np.linspace(0, self.sample_rate/2, magnitude.shape[0])
        freq_spectrum = np.mean(magnitude, axis=1)

        # 주파수 대역 정의
        bands = [
            (0, 100, "sub_bass"),
            (100, 300, "bass"),
            (300, 800, "low_mid"),
            (800, 2000, "mid"),
            (2000, 4000, "high_mid"),
            (4000, 8000, "high")
        ]

        band_energies = {}
        for low, high, name in bands:
            mask = (freq_bins >= low) & (freq_bins <= high)
            if np.any(mask):
                band_energies[f"energy_{name}"] = np.mean(freq_spectrum[mask])
            else:
                band_energies[f"energy_{name}"] = 0

        # 시간적 특징
        onset_frames = librosa.onset.onset_detect(y=audio, sr=self.sample_rate, hop_length=512)
        onset_rate = len(onset_frames) / (len(audio) / self.sample_rate)

        # 에너지 변동성
        frame_length = 2048
        hop_length = 512
        energy_frames = []
        for i in range(0, len(audio) - frame_length, hop_length):
            frame = audio[i:i+frame_length]
            frame_energy = np.sum(frame**2)
            energy_frames.append(frame_energy)

        energy_variability = np.std(energy_frames) / np.mean(energy_frames) if np.mean(energy_frames) > 0 else 0

        # 특징 벡터 생성
        features = [
            rms_energy, peak_amplitude, energy_variability,
            spectral_centroid, spectral_bandwidth, onset_rate,
            band_energies['energy_sub_bass'], band_energies['energy_bass'],
            band_energies['energy_low_mid'], band_energies['energy_mid'],
            band_energies['energy_high_mid'], band_energies['energy_high'],
            spectral_contrast[0] if len(spectral_contrast) > 0 else 0
        ]

        return np.array(features)

    def load_training_data(self):
        """훈련 데이터 로드 및 전처리"""

        print("📚 훈련 데이터 로드 중...")

        base_path = r"C:\Users\djm34\OneDrive\바탕 화면\환경소리_data"

        X = []  # 특징
        y = []  # 라벨

        categories = {
            'Factory Background': '공장배경음',
            'Fire': '화재',
            'Spark': '스파크',
            'Gas Leak': '가스누출',
            'Scream': '비명소리'
        }

        for category_en, category_ko in categories.items():
            category_path = os.path.join(base_path, category_ko)

            if not os.path.exists(category_path):
                print(f"⚠️ 폴더 없음: {category_path}")
                continue

            audio_files = list(Path(category_path).glob("*.wav"))[:20]  # 카테고리당 최대 20개

            print(f"   📁 {category_en}: {len(audio_files)}개 파일 처리 중...")

            for i, audio_path in enumerate(audio_files):
                try:
                    # 오디오 로드 (5초씩)
                    audio, sr = librosa.load(str(audio_path), sr=self.sample_rate, duration=5)

                    if len(audio) < self.sample_rate:  # 1초 미만이면 스킵
                        continue

                    # 특징 추출
                    features = self.extract_features(audio)

                    X.append(features)
                    y.append(self.label_encoder[category_en])

                    if (i + 1) % 5 == 0:
                        print(f"      ✅ {i+1}/{len(audio_files)} 완료")

                except Exception as e:
                    print(f"      ❌ {audio_path.name}: {e}")

        X = np.array(X)
        y = np.array(y)

        print(f"📊 로드 완료: {X.shape[0]}개 샘플, {X.shape[1]}개 특징")
        print(f"📊 클래스 분포: {np.bincount(y)}")

        return X, y

    def train_models(self):
        """여러 모델 훈련"""

        print("\n🤖 모델 훈련 시작...")

        # 데이터 로드
        X, y = self.load_training_data()

        if len(X) == 0:
            print("❌ 훈련 데이터가 없습니다.")
            return

        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # 특징 정규화
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # 여러 모델 훈련
        models_to_train = {
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'extra_trees': ExtraTreesClassifier(n_estimators=100, random_state=42)
        }

        results = {}

        for model_name, model in models_to_train.items():
            print(f"\n🔧 {model_name} 훈련 중...")

            # 훈련
            if model_name == 'logistic_regression':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

            # 성능 평가
            accuracy = np.mean(y_pred == y_test)

            print(f"   ✅ 정확도: {accuracy:.3f}")

            # 상세 분류 보고서
            target_names = [self.label_decoder[i] for i in range(len(self.label_decoder))]
            report = classification_report(y_test, y_pred, target_names=target_names,
                                         output_dict=True, zero_division=0)

            self.models[model_name] = model
            results[model_name] = {
                'accuracy': accuracy,
                'classification_report': report,
                'confusion_matrix': confusion_matrix(y_test, y_pred)
            }

            print(f"   📊 클래스별 F1-Score:")
            for class_name, metrics in report.items():
                if isinstance(metrics, dict) and 'f1-score' in metrics:
                    print(f"      {class_name}: {metrics['f1-score']:.3f}")

        return results

    def predict(self, audio_path, use_ensemble=True):
        """오디오 파일에 대한 예측"""

        try:
            # 오디오 로드
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)

            if len(audio) == 0:
                return {"error": "빈 오디오 파일"}

            # 특징 추출
            features = self.extract_features(audio).reshape(1, -1)

            # 모델별 예측
            predictions = {}
            probabilities = {}

            for model_name, model in self.models.items():
                if model_name == 'logistic_regression':
                    features_scaled = self.scaler.transform(features)
                    pred = model.predict(features_scaled)[0]
                    proba = model.predict_proba(features_scaled)[0]
                else:
                    pred = model.predict(features)[0]
                    proba = model.predict_proba(features)[0]

                predictions[model_name] = self.label_decoder[pred]
                probabilities[model_name] = {
                    self.label_decoder[i]: prob for i, prob in enumerate(proba)
                }

            # 앙상블 예측 (다수결)
            if use_ensemble and len(predictions) > 1:
                pred_counts = {}
                for pred in predictions.values():
                    pred_counts[pred] = pred_counts.get(pred, 0) + 1

                ensemble_pred = max(pred_counts.items(), key=lambda x: x[1])[0]
                ensemble_confidence = pred_counts[ensemble_pred] / len(predictions)
            else:
                ensemble_pred = list(predictions.values())[0]
                ensemble_confidence = 1.0

            result = {
                'file_path': audio_path,
                'ensemble_prediction': ensemble_pred,
                'ensemble_confidence': ensemble_confidence,
                'individual_predictions': predictions,
                'probabilities': probabilities,
                'is_emergency': ensemble_pred != 'Factory Background'
            }

            return result

        except Exception as e:
            return {"error": f"예측 중 오류: {str(e)}"}

    def save_models(self, save_path="trained_emergency_models.pkl"):
        """훈련된 모델들 저장"""

        model_data = {
            'models': self.models,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'label_encoder': self.label_encoder,
            'label_decoder': self.label_decoder
        }

        joblib.dump(model_data, save_path)
        print(f"💾 모델 저장 완료: {save_path}")

    def load_models(self, load_path="trained_emergency_models.pkl"):
        """저장된 모델들 로드"""

        if not os.path.exists(load_path):
            print(f"❌ 모델 파일 없음: {load_path}")
            return False

        model_data = joblib.load(load_path)

        self.models = model_data['models']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.label_encoder = model_data['label_encoder']
        self.label_decoder = model_data['label_decoder']

        print(f"📂 모델 로드 완료: {load_path}")
        print(f"🤖 로드된 모델: {list(self.models.keys())}")
        return True

def main():
    """메인 실행 함수"""

    print("🤖 실제 머신러닝 모델 기반 비상상황 감지기")
    print("=" * 60)

    detector = EmergencyDetectionModel()

    # 모델 훈련
    print("1️⃣ 모델 훈련 단계")
    results = detector.train_models()

    if results:
        # 모델 저장
        detector.save_models()

        # 성능 요약
        print(f"\n📊 훈련 결과 요약:")
        for model_name, result in results.items():
            print(f"   🤖 {model_name}: 정확도 {result['accuracy']:.3f}")

        # 테스트 예측
        print(f"\n2️⃣ 테스트 예측 단계")

        # 테스트 파일들
        test_files = []
        base_path = r"C:\Users\djm34\OneDrive\바탕 화면\환경소리_data"

        for category in ['화재', '스파크', '가스누출', '비명소리', '공장배경음']:
            category_path = os.path.join(base_path, category)
            if os.path.exists(category_path):
                files = list(Path(category_path).glob("*.wav"))[:2]  # 각각 2개씩
                test_files.extend([str(f) for f in files])

        # 예측 테스트
        for test_file in test_files[:5]:  # 5개만 테스트
            result = detector.predict(test_file)

            if 'error' not in result:
                print(f"\n🎵 {Path(test_file).name}")
                print(f"   🎯 앙상블 예측: {result['ensemble_prediction']} (신뢰도: {result['ensemble_confidence']:.2f})")
                print(f"   🤖 개별 모델 예측: {result['individual_predictions']}")

                if result['is_emergency']:
                    print(f"   🚨 비상상황 감지!")
                else:
                    print(f"   ✅ 정상 상황")

if __name__ == "__main__":
    main()
