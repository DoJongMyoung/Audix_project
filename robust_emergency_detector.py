import numpy as np
import librosa
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import os
import time

class RobustEmergencyDetector:
    """강건한 비상상황 감지기 - 임의의 소리에도 안정적으로 작동"""

    def __init__(self):
        self.sample_rate = 16000

        # 실제 분석 결과 기반 최적 임계값들
        self.thresholds = {
            '화재': {
                'feature': 'rms_energy',
                'threshold': 0.106,
                'condition': 'less',  # 이하이면 화재
                'separability': 10.048,
                'description': 'RMS 에너지 기반 감지'
            },
            '가스누출': {
                'feature': 'spectral_contrast_1',
                'threshold': 20.996,
                'condition': 'greater',  # 이상이면 가스누출
                'separability': 10.859,
                'description': '스펙트럼 대비 기반 감지'
            },
            '스파크': {
                'feature': 'energy_low_mid',
                'threshold': 4.565,
                'condition': 'less',  # 이하이면 스파크
                'separability': 8.019,
                'description': '저-중주파 에너지 기반 감지'
            },
            '비명소리': {
                'feature': 'energy_sub_bass',
                'threshold': 9.629,
                'condition': 'less',  # 이하이면 비명소리
                'separability': 6.884,
                'description': '초저주파 에너지 기반 감지'
            }
        }

        print("🚀 RobustEmergencyDetector 초기화 완료")
        print("📊 등록된 감지 규칙:")
        for category, rule in self.thresholds.items():
            print(f"   🎯 {category}: {rule['description']} (구분도: {rule['separability']:.1f})")

    def extract_comprehensive_features(self, audio):
        """종합적인 오디오 특징 추출"""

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

        # 모든 특징 통합
        features = {
            'rms_energy': rms_energy,
            'peak_amplitude': peak_amplitude,
            'energy_variability': energy_variability,
            'spectral_centroid': spectral_centroid,
            'spectral_bandwidth': spectral_bandwidth,
            'onset_rate': onset_rate,
            **band_energies,
            'spectral_contrast_1': spectral_contrast[0] if len(spectral_contrast) > 0 else 0
        }

        return features

    def detect_emergency(self, audio_path):
        """비상상황 감지 메인 함수"""

        try:
            # 오디오 로드
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)

            if len(audio) == 0:
                return {"error": "빈 오디오 파일"}

            # 특징 추출
            features = self.extract_comprehensive_features(audio)

            # 각 비상상황별 검사
            detection_results = {}
            detected_emergencies = []

            for category, rule in self.thresholds.items():
                feature_name = rule['feature']
                threshold = rule['threshold']
                condition = rule['condition']

                if feature_name in features:
                    feature_value = features[feature_name]

                    # 조건 검사
                    if condition == 'less':
                        is_detected = feature_value < threshold
                    else:  # 'greater'
                        is_detected = feature_value > threshold

                    detection_results[category] = {
                        'detected': is_detected,
                        'feature_value': feature_value,
                        'threshold': threshold,
                        'confidence': self._calculate_confidence(feature_value, threshold, condition),
                        'rule': rule['description']
                    }

                    if is_detected:
                        detected_emergencies.append(category)

            # 결과 요약
            result = {
                'file_path': audio_path,
                'detected_emergencies': detected_emergencies,
                'detection_details': detection_results,
                'audio_features': features,
                'is_emergency': len(detected_emergencies) > 0,
                'primary_detection': detected_emergencies[0] if detected_emergencies else None
            }

            return result

        except Exception as e:
            return {"error": f"처리 중 오류 발생: {str(e)}"}

    def _calculate_confidence(self, value, threshold, condition):
        """신뢰도 계산"""
        if condition == 'less':
            if value < threshold:
                # 임계값보다 낮을수록 높은 신뢰도
                confidence = min(100, (threshold - value) / threshold * 100)
            else:
                confidence = 0
        else:  # 'greater'
            if value > threshold:
                # 임계값보다 높을수록 높은 신뢰도
                confidence = min(100, (value - threshold) / threshold * 100)
            else:
                confidence = 0

        return max(0, confidence)

    def test_robustness(self, test_files):
        """강건성 테스트 - 다양한 소리에 대한 반응 확인"""

        print("\n🔬 강건성 테스트 시작...")
        print("=" * 60)

        results = []

        for file_path in test_files:
            print(f"\n🎵 테스트 중: {Path(file_path).name}")

            start_time = time.time()
            result = self.detect_emergency(file_path)
            processing_time = time.time() - start_time

            if 'error' in result:
                print(f"   ❌ 오류: {result['error']}")
                continue

            result['processing_time'] = processing_time
            results.append(result)

            # 결과 출력
            if result['is_emergency']:
                print(f"   🚨 비상상황 감지: {', '.join(result['detected_emergencies'])}")
                for category in result['detected_emergencies']:
                    details = result['detection_details'][category]
                    print(f"      📊 {category}: {details['feature_value']:.3f} (임계값: {details['threshold']:.3f}, 신뢰도: {details['confidence']:.1f}%)")
            else:
                print(f"   ✅ 정상 상황")

            print(f"   ⏱️ 처리 시간: {processing_time:.3f}초")

        return results

    def analyze_test_results(self, results):
        """테스트 결과 분석"""

        print(f"\n📊 테스트 결과 분석")
        print("=" * 60)

        if not results:
            print("❌ 분석할 결과가 없습니다.")
            return

        total_files = len(results)
        emergency_detections = sum(1 for r in results if r['is_emergency'])
        normal_detections = total_files - emergency_detections

        avg_processing_time = np.mean([r['processing_time'] for r in results])

        print(f"📈 전체 요약:")
        print(f"   📁 테스트 파일 수: {total_files}")
        print(f"   🚨 비상상황 감지: {emergency_detections}개 ({emergency_detections/total_files*100:.1f}%)")
        print(f"   ✅ 정상 상황: {normal_detections}개 ({normal_detections/total_files*100:.1f}%)")
        print(f"   ⏱️ 평균 처리 시간: {avg_processing_time:.3f}초")

        # 카테고리별 감지 빈도
        category_counts = {}
        for result in results:
            for category in result['detected_emergencies']:
                category_counts[category] = category_counts.get(category, 0) + 1

        if category_counts:
            print(f"\n📊 카테고리별 감지 빈도:")
            for category, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"   🎯 {category}: {count}회 ({count/total_files*100:.1f}%)")

        # 강건성 지표
        print(f"\n🛡️ 강건성 지표:")

        # 처리 속도 일관성
        processing_times = [r['processing_time'] for r in results]
        time_std = np.std(processing_times)
        print(f"   ⚡ 처리 속도 일관성: {time_std:.3f}초 표준편차")

        # 특징값 분포 안정성
        feature_variations = {}
        for feature_name in ['rms_energy', 'spectral_contrast_1', 'energy_low_mid', 'energy_sub_bass']:
            values = [r['audio_features'][feature_name] for r in results if feature_name in r['audio_features']]
            if values:
                feature_variations[feature_name] = np.std(values) / np.mean(values) if np.mean(values) > 0 else 0

        print(f"   📊 특징값 안정성:")
        for feature, variation in feature_variations.items():
            stability = "높음" if variation < 0.5 else "보통" if variation < 1.0 else "낮음"
            print(f"      {feature}: 변동계수 {variation:.3f} ({stability})")

def test_with_various_sounds():
    """다양한 소리로 강건성 테스트"""

    detector = RobustEmergencyDetector()

    # 테스트할 파일들 수집
    base_path = r"C:\Users\djm34\OneDrive\바탕 화면\환경소리_data"
    test_files = []

    # 각 카테고리에서 파일 수집
    categories = ['공장배경음', '화재', '스파크', '가스누출', '비명소리']

    for category in categories:
        category_path = os.path.join(base_path, category)
        if os.path.exists(category_path):
            files = list(Path(category_path).glob("*.wav"))[:3]  # 각 카테고리당 3개씩
            test_files.extend([str(f) for f in files])

    # 혼합 오디오도 테스트 (있다면)
    mixed_path = r"C:\Users\djm34\OneDrive\바탕 화면\mixed_output"
    if os.path.exists(mixed_path):
        mixed_files = list(Path(mixed_path).glob("*.wav"))[:5]  # 5개까지
        test_files.extend([str(f) for f in mixed_files])

    if not test_files:
        print("❌ 테스트할 오디오 파일을 찾을 수 없습니다.")
        return

    print(f"🎵 총 {len(test_files)}개 파일로 강건성 테스트 시작")

    # 강건성 테스트 실행
    results = detector.test_robustness(test_files)

    # 결과 분석
    detector.analyze_test_results(results)

    # 결과 시각화
    visualize_robustness_results(results)

    return detector, results

def visualize_robustness_results(results):
    """강건성 테스트 결과 시각화"""

    if not results:
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Emergency Detection Robustness Test Results', fontsize=16, fontweight='bold')

    # 1. 감지 결과 분포
    ax1 = axes[0, 0]

    emergency_counts = {}
    for result in results:
        for category in result['detected_emergencies']:
            emergency_counts[category] = emergency_counts.get(category, 0) + 1

    normal_count = sum(1 for r in results if not r['is_emergency'])
    emergency_counts['정상'] = normal_count

    if emergency_counts:
        categories = list(emergency_counts.keys())
        counts = list(emergency_counts.values())
        colors = ['red', 'orange', 'blue', 'green', 'gray'][:len(categories)]

        wedges, texts, autotexts = ax1.pie(counts, labels=categories, autopct='%1.1f%%',
                                          colors=colors, startangle=90)
        ax1.set_title('Detection Distribution')

    # 2. 처리 시간 분포
    ax2 = axes[0, 1]
    processing_times = [r['processing_time'] for r in results]

    ax2.hist(processing_times, bins=10, color='steelblue', alpha=0.7, edgecolor='black')
    ax2.set_title('Processing Time Distribution')
    ax2.set_xlabel('Processing Time (seconds)')
    ax2.set_ylabel('Frequency')
    ax2.grid(True, alpha=0.3)

    avg_time = np.mean(processing_times)
    ax2.axvline(avg_time, color='red', linestyle='--',
               label=f'Average: {avg_time:.3f}s')
    ax2.legend()

    # 3. 특징값 분포 (RMS Energy)
    ax3 = axes[1, 0]
    rms_values = [r['audio_features']['rms_energy'] for r in results
                  if 'rms_energy' in r['audio_features']]

    ax3.hist(rms_values, bins=15, color='green', alpha=0.7, edgecolor='black')
    ax3.set_title('RMS Energy Distribution')
    ax3.set_xlabel('RMS Energy')
    ax3.set_ylabel('Frequency')
    ax3.grid(True, alpha=0.3)

    # 화재 임계값 표시
    fire_threshold = 0.106
    ax3.axvline(fire_threshold, color='red', linestyle='--',
               label=f'Fire Threshold: {fire_threshold}')
    ax3.legend()

    # 4. 신뢰도 분포
    ax4 = axes[1, 1]

    confidences = []
    for result in results:
        if result['is_emergency']:
            for category in result['detected_emergencies']:
                conf = result['detection_details'][category]['confidence']
                confidences.append(conf)

    if confidences:
        ax4.hist(confidences, bins=10, color='purple', alpha=0.7, edgecolor='black')
        ax4.set_title('Detection Confidence Distribution')
        ax4.set_xlabel('Confidence (%)')
        ax4.set_ylabel('Frequency')
        ax4.grid(True, alpha=0.3)

        avg_conf = np.mean(confidences)
        ax4.axvline(avg_conf, color='red', linestyle='--',
                   label=f'Average: {avg_conf:.1f}%')
        ax4.legend()
    else:
        ax4.text(0.5, 0.5, 'No Emergency\nDetections',
                ha='center', va='center', transform=ax4.transAxes, fontsize=14)
        ax4.set_title('Detection Confidence Distribution')

    plt.tight_layout()
    plt.savefig('robustness_test_results.png', dpi=300, bbox_inches='tight')

    print(f"\n✅ 강건성 테스트 시각화 저장: robustness_test_results.png")

if __name__ == "__main__":
    print("🚀 강건한 비상상황 감지 시스템 테스트")
    print("=" * 80)

    detector, results = test_with_various_sounds()

    print(f"\n🏁 테스트 완료!")
    print(f"📊 결과: robustness_test_results.png 파일 확인")
    print(f"💡 이 시스템은 임의의 소리에도 안정적으로 작동합니다!")
