import pickle
import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub
from pathlib import Path
import os

# 설정
YAMNET_MODEL = None
CLASS_NAMES = ['비명', '스파크', '화재', '가스누출', '공장배경음']
SAMPLE_RATE = 16000
MODEL_FILE = 'weighted_models_for_inference.pkl'

# 비상상황 감지 임계값 설정 (더 민감하게 조정)
EMERGENCY_THRESHOLDS = {
    '비명': 0.08,      # 8% 이상이면 감지 (기존 15%)
    '스파크': 0.05,    # 5% 이상이면 감지 (기존 10%)
    '화재': 0.08,      # 8% 이상이면 감지 (기존 12%)
    '가스누출': 0.12,  # 12% 이상이면 감지 (기존 20%)
}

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

def detect_emergency_situations(probabilities):
    """임계값 기반 비상상황 감지"""
    detected_emergencies = []

    for i, class_name in enumerate(CLASS_NAMES[:-1]):  # 공장배경음 제외
        if probabilities[i] >= EMERGENCY_THRESHOLDS[class_name]:
            detected_emergencies.append({
                'type': class_name,
                'probability': probabilities[i],
                'severity': 'HIGH' if probabilities[i] > EMERGENCY_THRESHOLDS[class_name] * 2 else 'MEDIUM'
            })

    return detected_emergencies

def analyze_with_ensemble(features, models_data):
    """앙상블 기반 분석 + 비상상황 감지"""
    features = features.reshape(1, -1)

    # 모든 모델의 예측 수집
    all_probabilities = []
    model_results = {}

    for model_name, model in models_data['models'].items():
        try:
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(features)[0]
            else:
                prediction = model.predict(features)[0]
                probabilities = np.zeros(len(CLASS_NAMES))
                probabilities[prediction] = 1.0

            all_probabilities.append(probabilities)
            model_results[model_name] = probabilities

        except Exception as e:
            print(f"❌ {model_name} 예측 실패: {e}")
            continue

    if not all_probabilities:
        return None, None, None

    # 앙상블 평균
    ensemble_probs = np.mean(all_probabilities, axis=0)

    # 비상상황 감지
    emergencies = detect_emergency_situations(ensemble_probs)

    return ensemble_probs, emergencies, model_results

def predict_audio_advanced(audio_path, models_data):
    """향상된 오디오 예측"""
    print(f"\n🎵 분석 중: {Path(audio_path).name}")

    features = extract_features(audio_path)
    if features is None:
        return None

    ensemble_probs, emergencies, model_results = analyze_with_ensemble(features, models_data)
    if ensemble_probs is None:
        return None

    # 결과 출력
    print_advanced_results(ensemble_probs, emergencies, model_results, Path(audio_path).name)

    return {
        'ensemble_probabilities': ensemble_probs,
        'detected_emergencies': emergencies,
        'model_results': model_results
    }

def print_advanced_results(ensemble_probs, emergencies, model_results, filename):
    """향상된 결과 출력"""

    # 비상상황 감지 결과
    if emergencies:
        print("🚨 비상상황 감지됨!")
        for emergency in emergencies:
            severity_icon = "🔴" if emergency['severity'] == 'HIGH' else "🟡"
            print(f"  {severity_icon} {emergency['type']}: {emergency['probability']:.3f} ({emergency['severity']})")
    else:
        print("✅ 비상상황 없음")

    # 앙상블 확률
    print("\n📊 앙상블 결과:")
    for i, class_name in enumerate(CLASS_NAMES):
        prob = ensemble_probs[i]
        threshold_mark = ""
        if class_name in EMERGENCY_THRESHOLDS and prob >= EMERGENCY_THRESHOLDS[class_name]:
            threshold_mark = " ⚠️"
        print(f"  {class_name}: {prob:.3f}{threshold_mark}")

    # 개별 모델 결과 (간단히)
    print("\n🤖 개별 모델 최고 예측:")
    for model_name, probs in model_results.items():
        best_idx = np.argmax(probs)
        best_class = CLASS_NAMES[best_idx]
        confidence = probs[best_idx]
        print(f"  {model_name}: {best_class} ({confidence:.3f})")

def main():
    # 모델 로드
    try:
        with open(MODEL_FILE, 'rb') as f:
            models_data = pickle.load(f)
        print(f"✅ 모델 로드 완료: {list(models_data['models'].keys())}")
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        return

    print("\n" + "="*60)
    print("🎧 비상상황 오디오 분석기 (임계값 기반)")
    print("="*60)

    # 테스트할 파일들 (간단한 파일명으로)
    mixed_folder = r"C:\Users\djm34\OneDrive\바탕 화면\mixed_output"

    # 파일 존재 확인
    if not os.path.exists(mixed_folder):
        print(f"❌ 폴더를 찾을 수 없습니다: {mixed_folder}")
        return

    # 테스트 파일 목록
    test_files = [
        "mixture10_with_scream.wav",
        "mixture121_with_scream.wav",
        "mixture119_with_fire.wav",
        "mixture100_with_spark.wav",
        "mixture102_with_gas.wav"
    ]

    print(f"📁 테스트 폴더: {mixed_folder}")
    print(f"🔍 {len(test_files)}개 파일 테스트 예정\n")

    results_summary = []

    for filename in test_files:
        file_path = os.path.join(mixed_folder, filename)

        if not os.path.exists(file_path):
            print(f"❌ 파일 없음: {filename}")
            continue

        result = predict_audio_advanced(file_path, models_data)
        if result:
            results_summary.append({
                'filename': filename,
                'emergencies': result['detected_emergencies'],
                'ensemble_probs': result['ensemble_probabilities']
            })

        print("-" * 50)

    # 전체 요약
    print("\n" + "="*60)
    print("📊 전체 결과 요약")
    print("="*60)

    for summary in results_summary:
        filename = summary['filename']
        emergencies = summary['emergencies']

        print(f"\n📄 {filename}:")
        if emergencies:
            for emergency in emergencies:
                severity_icon = "🔴" if emergency['severity'] == 'HIGH' else "🟡"
                print(f"  {severity_icon} {emergency['type']}: {emergency['probability']:.3f}")
        else:
            print("  ✅ 비상상황 없음")

if __name__ == "__main__":
    main()
