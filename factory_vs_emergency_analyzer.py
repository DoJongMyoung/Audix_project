import numpy as np
import librosa
import matplotlib.pyplot as plt
from pathlib import Path
import os
from collections import defaultdict
import seaborn as sns

def analyze_factory_vs_emergency_characteristics():
    """공장소리 vs 각 비상상황소리 카테고리별 특징 비교 분석"""

    print("🏭 vs 🚨 Factory vs Individual Emergency Categories Analysis")
    print("=" * 70)

    # 경로 설정
    base_path = r"C:\Users\djm34\OneDrive\바탕 화면\환경소리_data"

    # 각 카테고리를 개별적으로 정의
    all_categories = {
        'Factory Background': os.path.join(base_path, '공장배경음'),
        'Fire': os.path.join(base_path, '화재'),
        'Spark': os.path.join(base_path, '스파크'),
        'Gas Leak': os.path.join(base_path, '가스누출'),
        'Scream': os.path.join(base_path, '비명소리')
    }

    # 각 카테고리별 특징 추출
    category_features = {}

    for category_name, folder_path in all_categories.items():
        print(f"\n🔍 Analyzing {category_name}...")
        category_features[category_name] = extract_category_features(folder_path, category_name)

    # 공장소리 vs 각 비상상황 개별 비교
    comparison_results = {}
    factory_features = category_features['Factory Background']

    for emergency_category in ['Fire', 'Spark', 'Gas Leak', 'Scream']:
        if emergency_category in category_features:
            print(f"\n📊 Comparing Factory vs {emergency_category}...")
            comparison_results[emergency_category] = compare_two_categories(
                factory_features, category_features[emergency_category],
                'Factory Background', emergency_category
            )

    # 비상상황 카테고리들 간 비교
    emergency_categories = ['Fire', 'Spark', 'Gas Leak', 'Scream']
    emergency_comparisons = {}

    for i, cat1 in enumerate(emergency_categories):
        for cat2 in emergency_categories[i+1:]:
            if cat1 in category_features and cat2 in category_features:
                print(f"\n🔄 Comparing {cat1} vs {cat2}...")
                emergency_comparisons[f"{cat1}_vs_{cat2}"] = compare_two_categories(
                    category_features[cat1], category_features[cat2], cat1, cat2
                )

    # 결과 시각화 및 저장
    visualize_individual_comparisons(category_features, comparison_results)
    save_detailed_results(category_features, comparison_results, emergency_comparisons)

    # 카테고리별 분리 전략 제시
    suggest_individual_strategies(comparison_results, emergency_comparisons)

    return category_features, comparison_results, emergency_comparisons

def extract_category_features(folder_path, category_name):
    """개별 카테고리의 특징 추출"""

    if not os.path.exists(folder_path):
        print(f"⚠️ Folder not found: {folder_path}")
        return []

    print(f"   📁 Processing folder: {folder_path}")

    # 오디오 파일 찾기
    audio_files = []
    for ext in ['.wav', '.mp3', '.flac']:
        audio_files.extend(Path(folder_path).glob(f"*{ext}"))

    category_features = []

    # 파일별 특징 추출 (최대 20개)
    for i, audio_path in enumerate(audio_files[:20]):
        try:
            features = extract_comprehensive_features(str(audio_path))
            features['category'] = category_name
            features['filename'] = audio_path.name
            category_features.append(features)

            if (i + 1) % 5 == 0:
                print(f"      ✅ Processed {i+1}/{min(len(audio_files), 20)} files")

        except Exception as e:
            print(f"      ❌ Failed: {audio_path.name} - {e}")

    print(f"   📊 Total {category_name} features extracted: {len(category_features)}")
    return category_features

def compare_two_categories(features1, features2, name1, name2):
    """두 카테고리 간 특징 비교"""

    if not features1 or not features2:
        print(f"⚠️ Cannot compare {name1} vs {name2} - missing data")
        return {}

    # 특징 이름들 (숫자 특징만)
    feature_names = [key for key in features1[0].keys()
                    if key not in ['category', 'filename'] and
                    isinstance(features1[0][key], (int, float, np.number))]

    comparison_results = {}

    for feature_name in feature_names:
        # 각 카테고리의 특징값 추출
        values1 = [f[feature_name] for f in features1 if not np.isnan(f[feature_name])]
        values2 = [f[feature_name] for f in features2 if not np.isnan(f[feature_name])]

        if len(values1) == 0 or len(values2) == 0:
            continue

        # 통계 계산
        mean1 = np.mean(values1)
        std1 = np.std(values1)
        mean2 = np.mean(values2)
        std2 = np.std(values2)

        # 분리도 계산 (Cohen's d)
        pooled_std = np.sqrt(((len(values1)-1)*std1**2 +
                             (len(values2)-1)*std2**2) /
                            (len(values1) + len(values2) - 2))

        cohens_d = abs(mean1 - mean2) / pooled_std if pooled_std > 0 else 0

        comparison_results[feature_name] = {
            f'{name1}_mean': mean1,
            f'{name1}_std': std1,
            f'{name2}_mean': mean2,
            f'{name2}_std': std2,
            'cohens_d': cohens_d,
            'separability': cohens_d
        }

    # 상위 5개 특징 출력
    sorted_features = sorted(comparison_results.items(),
                           key=lambda x: x[1]['separability'], reverse=True)

    print(f"   🏆 Top 5 discriminative features for {name1} vs {name2}:")
    for i, (feature, stats) in enumerate(sorted_features[:5]):
        print(f"      {i+1}. {feature:20s} - Separability: {stats['separability']:.3f}")

    return comparison_results

def visualize_individual_comparisons(category_features, comparison_results):
    """개별 비교 결과 시각화"""

    # 1. 카테고리별 주요 특징 비교
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('Factory vs Individual Emergency Categories Comparison',
                fontsize=16, fontweight='bold')

    emergency_categories = ['Fire', 'Spark', 'Gas Leak', 'Scream']

    for idx, emergency_cat in enumerate(emergency_categories):
        if emergency_cat not in comparison_results:
            continue

        ax = axes[idx//2, idx%2]

        # 상위 8개 특징 선택
        top_features = sorted(comparison_results[emergency_cat].items(),
                             key=lambda x: x[1]['separability'], reverse=True)[:8]

        feature_names = [f[0] for f in top_features]
        separability_scores = [f[1]['separability'] for f in top_features]

        bars = ax.barh(range(len(feature_names)), separability_scores,
                      color='steelblue', alpha=0.7)

        ax.set_yticks(range(len(feature_names)))
        ax.set_yticklabels([name[:15] + '...' if len(name) > 15 else name
                           for name in feature_names])
        ax.set_xlabel('Separability Score')
        ax.set_title(f'Factory vs {emergency_cat}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        # 점수 표시
        for bar, score in zip(bars, separability_scores):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{score:.2f}', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('factory_vs_individual_categories.png', dpi=300, bbox_inches='tight')
    plt.savefig('factory_vs_individual_categories.pdf', bbox_inches='tight')

    # 2. 전체 카테고리 특징 히트맵
    create_feature_heatmap(category_features)

    print(f"\n✅ Individual comparison visualizations saved:")
    print(f"   - factory_vs_individual_categories.png")
    print(f"   - category_features_heatmap.png")

def create_feature_heatmap(category_features):
    """카테고리별 주요 특징 히트맵"""

    # 주요 특징들 선택
    key_features = [
        'rms_energy', 'peak_amplitude', 'dominant_freq', 'spectral_centroid',
        'energy_sub_bass', 'energy_bass', 'energy_low_mid', 'energy_mid',
        'energy_high_mid', 'energy_high', 'onset_rate', 'tempo'
    ]

    # 각 카테고리별 평균값 계산
    heatmap_data = []
    category_names = []

    for category, features in category_features.items():
        if not features:
            continue

        category_names.append(category)
        category_means = []

        for feature in key_features:
            values = [f[feature] for f in features if feature in f and not np.isnan(f[feature])]
            if values:
                category_means.append(np.mean(values))
            else:
                category_means.append(0)

        heatmap_data.append(category_means)

    # 정규화 (0-1 스케일)
    heatmap_data = np.array(heatmap_data)
    for i in range(heatmap_data.shape[1]):
        col = heatmap_data[:, i]
        if np.max(col) > np.min(col):
            heatmap_data[:, i] = (col - np.min(col)) / (np.max(col) - np.min(col))

    # 히트맵 생성
    plt.figure(figsize=(14, 8))

    im = plt.imshow(heatmap_data, aspect='auto', cmap='viridis', interpolation='nearest')

    plt.xticks(range(len(key_features)),
              [f.replace('_', '\n') for f in key_features], rotation=45, ha='right')
    plt.yticks(range(len(category_names)), category_names)
    plt.title('Category Feature Characteristics Heatmap\n(Normalized 0-1 scale)',
             fontsize=14, fontweight='bold')

    # 컬러바
    cbar = plt.colorbar(im, shrink=0.8)
    cbar.set_label('Normalized Feature Value', rotation=270, labelpad=20)

    # 값 표시
    for i in range(len(category_names)):
        for j in range(len(key_features)):
            plt.text(j, i, f'{heatmap_data[i, j]:.2f}',
                    ha='center', va='center', fontsize=8,
                    color='white' if heatmap_data[i, j] < 0.5 else 'black')

    plt.tight_layout()
    plt.savefig('category_features_heatmap.png', dpi=300, bbox_inches='tight')
    plt.savefig('category_features_heatmap.pdf', bbox_inches='tight')

def save_detailed_results(category_features, comparison_results, emergency_comparisons):
    """상세 결과를 파일로 저장"""

    # 1. 카테고리별 통계 저장
    with open('category_statistics.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("DETAILED CATEGORY STATISTICS\n")
        f.write("="*80 + "\n\n")

        for category, features in category_features.items():
            if not features:
                continue

            f.write(f"🔍 {category} ({len(features)} files):\n")
            f.write("-" * 50 + "\n")

            # 주요 특징 통계
            key_features = ['rms_energy', 'dominant_freq', 'spectral_centroid',
                           'energy_sub_bass', 'energy_bass', 'onset_rate']

            for feature in key_features:
                values = [feat[feature] for feat in features
                         if feature in feat and not np.isnan(feat[feature])]
                if values:
                    f.write(f"   {feature:20s}: Mean={np.mean(values):8.3f}, "
                           f"Std={np.std(values):6.3f}, Range={np.min(values):6.3f}-{np.max(values):6.3f}\n")

            f.write("\n")

    # 2. 분리도 결과 저장
    with open('separability_results.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("FACTORY vs EMERGENCY CATEGORIES SEPARABILITY\n")
        f.write("="*80 + "\n\n")

        for emergency_cat, results in comparison_results.items():
            f.write(f"🏭 Factory vs {emergency_cat} 🚨\n")
            f.write("-" * 40 + "\n")

            sorted_features = sorted(results.items(),
                                   key=lambda x: x[1]['separability'], reverse=True)

            f.write("Top 10 discriminative features:\n")
            for i, (feature, stats) in enumerate(sorted_features[:10]):
                f.write(f"   {i+1:2d}. {feature:25s} - Separability: {stats['separability']:.3f}\n")

            f.write("\n")

    print(f"\n💾 Detailed results saved:")
    print(f"   - category_statistics.txt")
    print(f"   - separability_results.txt")

def suggest_individual_strategies(comparison_results, emergency_comparisons):
    """개별 카테고리별 분리 전략 제안"""

    print(f"\n🎯 INDIVIDUAL CATEGORY SEPARATION STRATEGIES")
    print("=" * 70)

    # 공장 vs 각 비상상황 카테고리 전략
    for emergency_cat, results in comparison_results.items():
        print(f"\n🏭 Factory vs {emergency_cat} 🚨")
        print("-" * 50)

        # 상위 3개 특징
        top_features = sorted(results.items(),
                             key=lambda x: x[1]['separability'], reverse=True)[:3]

        excellent_count = sum(1 for _, stats in top_features if stats['separability'] > 0.8)
        good_count = sum(1 for _, stats in top_features if 0.5 <= stats['separability'] <= 0.8)

        print(f"   Best separability: {top_features[0][1]['separability']:.3f}")
        print(f"   Excellent features (>0.8): {excellent_count}")
        print(f"   Good features (0.5-0.8): {good_count}")

        print(f"   💡 Recommended approach:")
        if excellent_count >= 2:
            print(f"      ✅ Multi-threshold: Use top {excellent_count} features")
        elif good_count >= 3:
            print(f"      🟡 ML classifier: Combine {good_count} good features")
        else:
            print(f"      🔶 Single feature: Use best feature with threshold")

        # 최고 특징의 임계값 제안
        best_feature, best_stats = top_features[0]
        factory_mean = best_stats.get('Factory Background_mean', 0)
        emergency_mean = best_stats.get(f'{emergency_cat}_mean', 0)
        threshold = (factory_mean + emergency_mean) / 2

        if factory_mean > emergency_mean:
            rule = f"if {best_feature} > {threshold:.3f} → Factory"
        else:
            rule = f"if {best_feature} < {threshold:.3f} → Factory"

        print(f"   🎯 Simple rule: {rule}")

    # 비상상황 카테고리들 간 구분
    print(f"\n🚨 Emergency Categories Inter-Separation:")
    print("-" * 50)

    for comparison_name, results in emergency_comparisons.items():
        if not results:
            continue

        cat1, cat2 = comparison_name.split('_vs_')
        top_feature = max(results.items(), key=lambda x: x[1]['separability'])

        print(f"   {cat1} vs {cat2}: Best feature = {top_feature[0]} "
              f"(separability: {top_feature[1]['separability']:.3f})")

def extract_comprehensive_features(audio_path):
    """종합적인 오디오 특징 추출"""

    # 오디오 로드
    audio, sr = librosa.load(audio_path, sr=16000, duration=5)

    if len(audio) == 0:
        raise ValueError("Empty audio file")

    # 기본 통계
    rms_energy = np.sqrt(np.mean(audio**2))
    peak_amplitude = np.max(np.abs(audio))
    zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(audio)[0])

    # 주파수 도메인 특징
    stft = librosa.stft(audio, n_fft=2048, hop_length=512)
    magnitude = np.abs(stft)

    # 스펙트럴 특징
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)[0])
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0])
    spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr)[0])
    spectral_contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sr), axis=1)

    # 주파수 대역별 에너지
    freq_bins = np.linspace(0, sr/2, magnitude.shape[0])
    freq_spectrum = np.mean(magnitude, axis=1)

    # 주파수 대역 정의 (더 세분화)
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
    onset_frames = librosa.onset.onset_detect(y=audio, sr=sr, hop_length=512)
    onset_rate = len(onset_frames) / (len(audio) / sr)  # onsets per second

    # 템포 추정
    tempo, beats = librosa.beat.beat_track(y=audio, sr=sr)

    # 에너지 변동성
    frame_length = 2048
    hop_length = 512
    energy_frames = []
    for i in range(0, len(audio) - frame_length, hop_length):
        frame = audio[i:i+frame_length]
        frame_energy = np.sum(frame**2)
        energy_frames.append(frame_energy)

    energy_variability = np.std(energy_frames) / np.mean(energy_frames) if np.mean(energy_frames) > 0 else 0

    # MFCC 특징
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfcc_means = np.mean(mfccs, axis=1)
    mfcc_stds = np.std(mfccs, axis=1)

    # 도미넌트 주파수
    dominant_freq_idx = np.argmax(freq_spectrum)
    dominant_freq = freq_bins[dominant_freq_idx]

    # 모든 특징 통합
    features = {
        # 에너지 특징
        'rms_energy': rms_energy,
        'peak_amplitude': peak_amplitude,
        'energy_variability': energy_variability,

        # 주파수 특징
        'dominant_freq': dominant_freq,
        'spectral_centroid': spectral_centroid,
        'spectral_bandwidth': spectral_bandwidth,
        'spectral_rolloff': spectral_rolloff,
        'zero_crossing_rate': zero_crossing_rate,

        # 대역별 에너지
        **band_energies,

        # 시간적 특징
        'onset_rate': onset_rate,
        'tempo': tempo,

        # MFCC 특징 (첫 5개만)
        **{f'mfcc_{i+1}_mean': mfcc_means[i] for i in range(5)},
        **{f'mfcc_{i+1}_std': mfcc_stds[i] for i in range(5)},

        # 스펙트럴 대비 (첫 3개만)
        **{f'spectral_contrast_{i+1}': spectral_contrast[i] for i in range(3)}
    }

    return features

if __name__ == "__main__":
    print("🚀 Starting Individual Category Analysis...")

    category_features, comparison_results, emergency_comparisons = analyze_factory_vs_emergency_characteristics()

    print("\n🎉 Individual category analysis complete!")
    print("📊 Check the generated files:")
    print("   - factory_vs_individual_categories.png")
    print("   - category_features_heatmap.png")
    print("   - category_statistics.txt")
    print("   - separability_results.txt")
    print("💡 Review the individual separation strategies above")
