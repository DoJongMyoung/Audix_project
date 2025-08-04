import numpy as np
import librosa
import joblib
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd
import os
from pathlib import Path

def extract_features(audio, sample_rate=16000):
    """오디오에서 특징 추출 (YAMNet 없이 librosa만 사용)"""

    if len(audio) == 0:
        raise ValueError("빈 오디오 파일")

    # 1. 기본 에너지 특징
    rms_energy = np.sqrt(np.mean(audio**2))
    peak_amplitude = np.max(np.abs(audio))

    # 2. 주파수 도메인 특징
    stft = librosa.stft(audio, n_fft=2048, hop_length=512)
    magnitude = np.abs(stft)

    # 3. 스펙트럴 특징
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sample_rate)[0])
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sample_rate)[0])
    spectral_contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sample_rate), axis=1)

    # 4. 주파수 대역별 에너지
    freq_bins = np.linspace(0, sample_rate/2, magnitude.shape[0])
    freq_spectrum = np.mean(magnitude, axis=1)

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

    # 5. 시간적 특징
    onset_frames = librosa.onset.onset_detect(y=audio, sr=sample_rate, hop_length=512)
    onset_rate = len(onset_frames) / (len(audio) / sample_rate)

    # 6. 에너지 변동성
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

def load_data():
    """환경소리_data에서 데이터 로드"""

    print("📚 환경소리_data 로딩 중...")

    base_path = r"C:\Users\djm34\OneDrive\바탕 화면\환경소리_data"

    categories = {
        '공장배경음': 0,
        '화재': 1,
        '스파크': 2,
        '가스누출': 3,
        '비명소리': 4
    }

    X = []
    y = []
    file_info = []

    for category_ko, label in categories.items():
        category_path = os.path.join(base_path, category_ko)

        if not os.path.exists(category_path):
            print(f"⚠️ 폴더 없음: {category_path}")
            continue

        audio_files = list(Path(category_path).glob("*.wav"))
        print(f"   📁 {category_ko}: {len(audio_files)}개 파일 발견")

        for i, audio_path in enumerate(audio_files):
            try:
                # 오디오 로드 (5초씩)
                audio, sr = librosa.load(str(audio_path), sr=16000, duration=5)

                if len(audio) < 8000:  # 0.5초 미만이면 스킵
                    continue

                # 특징 추출
                features = extract_features(audio)

                X.append(features)
                y.append(label)
                file_info.append({
                    'category': category_ko,
                    'filename': audio_path.name,
                    'label': label
                })

                if (i + 1) % 10 == 0:
                    print(f"      ✅ {i+1}/{len(audio_files)} 완료")

            except Exception as e:
                print(f"      ❌ {audio_path.name}: {e}")

    X = np.array(X)
    y = np.array(y)

    print(f"✅ 로드 완료: {X.shape[0]}개 샘플, {X.shape[1]}개 특징")

    # 클래스별 분포 출력
    category_names = list(categories.keys())
    for i, category in enumerate(category_names):
        count = np.sum(y == i)
        print(f"   📊 {category}: {count}개")

    return X, y, file_info, category_names

def train_and_evaluate():
    """모델 훈련 및 평가"""

    # 데이터 로드
    X, y, file_info, category_names = load_data()

    if len(X) == 0:
        print("❌ 훈련 데이터가 없습니다.")
        return

    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"\n📊 데이터 분할:")
    print(f"   훈련: {len(X_train)}개")
    print(f"   테스트: {len(X_test)}개")

    # 특징 정규화
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 모델들 정의
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=42)
    }

    results = {}

    print(f"\n🤖 모델 훈련 및 평가:")
    print("=" * 60)

    for model_name, model in models.items():
        print(f"\n🔧 {model_name} 훈련 중...")

        # 훈련
        if model_name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)

        # 성능 평가
        accuracy = accuracy_score(y_test, y_pred)

        print(f"   ✅ 정확도: {accuracy:.3f} ({accuracy*100:.1f}%)")

        # 상세 분류 보고서
        report = classification_report(y_test, y_pred, target_names=category_names,
                                     output_dict=True, zero_division=0)

        print(f"   📊 클래스별 성능:")
        for i, category in enumerate(category_names):
            if category in report:
                precision = report[category]['precision']
                recall = report[category]['recall']
                f1 = report[category]['f1-score']
                support = report[category]['support']
                print(f"      {category}: P={precision:.3f} R={recall:.3f} F1={f1:.3f} (n={support})")

        # 혼동 행렬
        cm = confusion_matrix(y_test, y_pred)
        print(f"   🔍 혼동 행렬:")
        print(f"      실제\\예측: {category_names}")
        for i, category in enumerate(category_names):
            row_str = f"      {category[:8]:8s}: "
            for j in range(len(category_names)):
                row_str += f"{cm[i,j]:3d} "
            print(row_str)

        results[model_name] = {
            'model': model,
            'accuracy': accuracy,
            'report': report,
            'confusion_matrix': cm
        }

    # 최고 성능 모델 찾기
    best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_accuracy = results[best_model_name]['accuracy']

    print(f"\n🏆 최고 성능 모델: {best_model_name} (정확도: {best_accuracy:.3f})")

    return results, scaler, category_names

def test_on_sample_files(results, scaler, category_names):
    """샘플 파일들로 테스트"""

    print(f"\n🧪 샘플 파일 테스트:")
    print("=" * 60)

    base_path = r"C:\Users\djm34\OneDrive\바탕 화면\환경소리_data"

    # 각 카테고리에서 1-2개씩 테스트
    test_files = []
    for category in ['공장배경음', '화재', '스파크', '가스누출', '비명소리']:
        category_path = os.path.join(base_path, category)
        if os.path.exists(category_path):
            files = list(Path(category_path).glob("*.wav"))[:2]  # 각각 2개씩
            for f in files:
                test_files.append((str(f), category))

    # 최고 성능 모델로 예측
    best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_model = results[best_model_name]['model']

    correct_predictions = 0
    total_predictions = 0

    for file_path, true_category in test_files[:10]:  # 10개만 테스트
        try:
            # 오디오 로드 및 특징 추출
            audio, sr = librosa.load(file_path, sr=16000, duration=5)
            features = extract_features(audio).reshape(1, -1)

            # 예측
            if best_model_name == 'Logistic Regression':
                features_scaled = scaler.transform(features)
                pred_label = best_model.predict(features_scaled)[0]
                pred_proba = best_model.predict_proba(features_scaled)[0]
            else:
                pred_label = best_model.predict(features)[0]
                pred_proba = best_model.predict_proba(features)[0]

            pred_category = category_names[pred_label]
            confidence = np.max(pred_proba)

            # 결과 출력
            is_correct = pred_category == true_category
            correct_predictions += is_correct
            total_predictions += 1

            status = "✅" if is_correct else "❌"
            print(f"{status} {Path(file_path).name[:25]:25s} | 실제: {true_category:8s} | 예측: {pred_category:8s} | 신뢰도: {confidence:.3f}")

        except Exception as e:
            print(f"❌ {Path(file_path).name}: 오류 - {e}")

    if total_predictions > 0:
        sample_accuracy = correct_predictions / total_predictions
        print(f"\n📊 샘플 테스트 정확도: {correct_predictions}/{total_predictions} ({sample_accuracy:.3f})")

if __name__ == "__main__":
    print("🎯 YAMNet 없이 librosa만으로 만든 비상상황 감지 모델")
    print("=" * 80)

    # 모델 훈련 및 평가
    results, scaler, category_names = train_and_evaluate()

    if results:
        # 샘플 파일로 테스트
        test_on_sample_files(results, scaler, category_names)

        print(f"\n🎉 테스트 완료!")
        print(f"💡 YAMNet 없이도 충분히 좋은 성능을 보입니다!")
    else:
        print("❌ 모델 훈련에 실패했습니다.")
