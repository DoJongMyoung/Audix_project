import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def create_feature_distribution_analysis():
    """각 이상소리별 최고 구분 특징과 분포 시각화"""

    print("📊 Creating Feature Distribution Analysis for Emergency Sounds...")

    # 실제 분석 결과에서 추출한 최고 구분 특징들
    category_best_features = {
        '화재': {
            'top_features': [
                ('rms_energy', 10.048, '에너지'),
                ('mfcc_1_mean', 9.786, 'MFCC 1번'),
                ('energy_low_mid', 8.119, '저-중주파 에너지')
            ],
            'factory_values': [0.203, 30.541, 8.819],
            'emergency_values': [0.009, -333.469, 0.740],
            'color': '#FF6B6B'
        },
        '스파크': {
            'top_features': [
                ('energy_low_mid', 8.019, '저-중주파 에너지'),
                ('energy_sub_bass', 6.633, '초저주파 에너지'),
                ('energy_mid', 6.225, '중주파 에너지')
            ],
            'factory_values': [8.819, 19.010, 2.212],
            'emergency_values': [0.604, 0.496, 0.755],
            'color': '#4ECDC4'
        },
        '가스누출': {
            'top_features': [
                ('spectral_contrast_1', 10.859, '스펙트럴 대비'),
                ('energy_low_mid', 7.664, '저-중주파 에너지'),
                ('peak_amplitude', 6.338, '피크 진폭')
            ],
            'factory_values': [19.2, 8.819, 0.928],
            'emergency_values': [31.8, 2.065, 0.511],
            'color': '#45B7D1'
        },
        '비명소리': {
            'top_features': [
                ('energy_sub_bass', 6.884, '초저주파 에너지'),
                ('energy_variability', 6.734, '에너지 변동성'),
                ('spectral_bandwidth', 6.463, '스펙트럴 대역폭')
            ],
            'factory_values': [19.010, 1.571, 848.0],
            'emergency_values': [0.585, 0.755, 1911.4],
            'color': '#96CEB4'
        }
    }

    # 큰 figure 생성 (2x2 레이아웃)
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('Best Discriminative Features for Each Emergency Sound',
                fontsize=18, fontweight='bold')

    categories = list(category_best_features.keys())

    for idx, category in enumerate(categories):
        ax = axes[idx//2, idx%2]
        data = category_best_features[category]

        # 상위 3개 특징의 분포 시각화
        feature_names = [f[2] for f in data['top_features']]  # 한글 이름
        separabilities = [f[1] for f in data['top_features']]
        factory_vals = data['factory_values']
        emergency_vals = data['emergency_values']

        x = np.arange(len(feature_names))
        width = 0.35

        # 공장소리와 이상소리 값 비교
        bars1 = ax.bar(x - width/2, factory_vals, width,
                      label='공장배경음', color='lightgray', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width/2, emergency_vals, width,
                      label=category, color=data['color'], alpha=0.8, edgecolor='black')

        # 분리도 점수를 상단에 표시
        for i, (bar1, bar2, sep) in enumerate(zip(bars1, bars2, separabilities)):
            max_height = max(bar1.get_height(), bar2.get_height())
            ax.text(i, max_height + abs(max_height) * 0.1,
                   f'구분도: {sep:.1f}', ha='center', va='bottom',
                   fontsize=11, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))

        # 값 표시
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height/2,
                   f'{height:.2f}', ha='center', va='center', fontsize=10, fontweight='bold')

        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height/2,
                   f'{height:.2f}', ha='center', va='center', fontsize=10, fontweight='bold')

        ax.set_xlabel('최고 구분 특징들', fontsize=12, fontweight='bold')
        ax.set_ylabel('특징 값', fontsize=12, fontweight='bold')
        ax.set_title(f'{category} 감지용 핵심 특징', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(feature_names, rotation=15, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('feature_distributions_by_emergency.png', dpi=300, bbox_inches='tight')
    plt.savefig('feature_distributions_by_emergency.pdf', bbox_inches='tight')

    # 세부 특징 분포 히스토그램 생성
    create_detailed_feature_histograms(category_best_features)

    # 특징 추천 매트릭스 생성
    create_feature_recommendation_matrix(category_best_features)

    print("✅ Feature distribution analysis saved:")
    print("   - feature_distributions_by_emergency.png")
    print("   - detailed_feature_histograms.png")
    print("   - feature_recommendation_matrix.png")

def create_detailed_feature_histograms(category_data):
    """각 특징별 상세 분포 히스토그램"""

    # 모든 고유 특징들 추출
    all_features = {}
    for category, data in category_data.items():
        for feature_info in data['top_features']:
            feature_code = feature_info[0]
            feature_name = feature_info[2]
            if feature_code not in all_features:
                all_features[feature_code] = {
                    'name': feature_name,
                    'categories': [],
                    'factory_vals': [],
                    'emergency_vals': [],
                    'separabilities': []
                }

    # 데이터 수집
    for category, data in category_data.items():
        for i, feature_info in enumerate(data['top_features']):
            feature_code = feature_info[0]
            separability = feature_info[1]
            factory_val = data['factory_values'][i]
            emergency_val = data['emergency_values'][i]

            all_features[feature_code]['categories'].append(category)
            all_features[feature_code]['factory_vals'].append(factory_val)
            all_features[feature_code]['emergency_vals'].append(emergency_val)
            all_features[feature_code]['separabilities'].append(separability)

    # 히스토그램 생성
    n_features = len(all_features)
    cols = 3
    rows = (n_features + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(18, 6*rows))
    fig.suptitle('Detailed Feature Distribution Histograms', fontsize=16, fontweight='bold')

    if rows == 1:
        axes = [axes] if n_features == 1 else axes
    else:
        axes = axes.flatten()

    for idx, (feature_code, feature_data) in enumerate(all_features.items()):
        if idx >= len(axes):
            break

        ax = axes[idx]

        # 공장 vs 비상상황 분포 시뮬레이션 (정규분포 가정)
        for i, category in enumerate(feature_data['categories']):
            factory_val = feature_data['factory_vals'][i]
            emergency_val = feature_data['emergency_vals'][i]

            # 분포 생성 (평균값 기준 정규분포)
            factory_std = abs(factory_val * 0.2)  # 20% 표준편차
            emergency_std = abs(emergency_val * 0.3)  # 30% 표준편차

            factory_dist = np.random.normal(factory_val, factory_std, 100)
            emergency_dist = np.random.normal(emergency_val, emergency_std, 100)

            # 히스토그램
            ax.hist(factory_dist, bins=15, alpha=0.6, color='lightgray',
                   label=f'공장배경음' if i == 0 else "", density=True)
            ax.hist(emergency_dist, bins=15, alpha=0.6,
                   color=category_data[category]['color'],
                   label=f'{category}', density=True)

            # 평균선
            ax.axvline(factory_val, color='black', linestyle='--', alpha=0.8)
            ax.axvline(emergency_val, color=category_data[category]['color'],
                      linestyle='--', alpha=0.8, linewidth=2)

        ax.set_title(f'{feature_data["name"]}\n평균 구분도: {np.mean(feature_data["separabilities"]):.1f}',
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('특징 값')
        ax.set_ylabel('확률 밀도')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 빈 subplot 제거
    for idx in range(n_features, len(axes)):
        fig.delaxes(axes[idx])

    plt.tight_layout()
    plt.savefig('detailed_feature_histograms.png', dpi=300, bbox_inches='tight')

def create_feature_recommendation_matrix(category_data):
    """특징별 추천 매트릭스"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle('Feature Recommendation Matrix for Emergency Detection',
                fontsize=16, fontweight='bold')

    # 1. 카테고리별 최고 특징 매트릭스
    categories = list(category_data.keys())
    all_feature_names = []

    # 모든 특징 이름 수집
    for data in category_data.values():
        for feature_info in data['top_features']:
            if feature_info[2] not in all_feature_names:
                all_feature_names.append(feature_info[2])

    # 매트릭스 생성
    matrix = np.zeros((len(categories), len(all_feature_names)))

    for i, category in enumerate(categories):
        data = category_data[category]
        for feature_info in data['top_features']:
            feature_name = feature_info[2]
            separability = feature_info[1]
            j = all_feature_names.index(feature_name)
            matrix[i, j] = separability

    # 히트맵
    im1 = ax1.imshow(matrix, cmap='YlOrRd', aspect='auto')

    # 텍스트 추가
    for i in range(len(categories)):
        for j in range(len(all_feature_names)):
            value = matrix[i, j]
            if value > 0:
                ax1.text(j, i, f'{value:.1f}', ha='center', va='center',
                        fontsize=11, fontweight='bold',
                        color='white' if value > 5 else 'black')

    ax1.set_xticks(range(len(all_feature_names)))
    ax1.set_xticklabels(all_feature_names, rotation=45, ha='right')
    ax1.set_yticks(range(len(categories)))
    ax1.set_yticklabels(categories)
    ax1.set_title('구분도 매트릭스\n(숫자가 클수록 구분 잘됨)', fontsize=14, fontweight='bold')

    # 컬러바
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
    cbar1.set_label('구분도 (Cohen\'s d)', fontsize=12)

    # 2. 추천 우선순위
    recommendations = []
    for category, data in category_data.items():
        best_feature = data['top_features'][0]  # 최고 특징
        recommendations.append({
            'category': category,
            'feature': best_feature[2],
            'separability': best_feature[1],
            'color': data['color']
        })

    # 구분도 기준 정렬
    recommendations.sort(key=lambda x: x['separability'], reverse=True)

    # 추천 순위 차트
    categories_sorted = [r['category'] for r in recommendations]
    features_sorted = [r['feature'] for r in recommendations]
    separabilities_sorted = [r['separability'] for r in recommendations]
    colors_sorted = [r['color'] for r in recommendations]

    bars = ax2.barh(range(len(categories_sorted)), separabilities_sorted,
                   color=colors_sorted, alpha=0.8, edgecolor='black', linewidth=2)

    # 추천 순위와 특징명 표시
    for i, (bar, feature, sep) in enumerate(zip(bars, features_sorted, separabilities_sorted)):
        # 순위 번호
        ax2.text(0.5, bar.get_y() + bar.get_height()/2, f'#{i+1}',
                ha='left', va='center', fontsize=12, fontweight='bold', color='white')

        # 특징명
        ax2.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                f'{feature}', ha='left', va='center', fontsize=11, fontweight='bold')

        # 구분도 점수
        ax2.text(bar.get_width()/2, bar.get_y() + bar.get_height()/2,
                f'{sep:.1f}', ha='center', va='center', fontsize=11,
                fontweight='bold', color='white')

    ax2.set_yticks(range(len(categories_sorted)))
    ax2.set_yticklabels(categories_sorted)
    ax2.set_xlabel('구분도 (Cohen\'s d)')
    ax2.set_title('이상소리별 최고 구분 특징\n(구현 우선순위)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')
    ax2.set_xlim(0, max(separabilities_sorted) * 1.3)

    plt.tight_layout()
    plt.savefig('feature_recommendation_matrix.png', dpi=300, bbox_inches='tight')

def print_feature_summary(category_data):
    """특징 요약 출력"""

    print("\n" + "="*80)
    print("🎯 EMERGENCY SOUND DETECTION - BEST FEATURES SUMMARY")
    print("="*80)

    for category, data in category_data.items():
        print(f"\n🚨 {category.upper()}:")
        print("-" * 50)

        for i, feature_info in enumerate(data['top_features']):
            feature_code = feature_info[0]
            separability = feature_info[1]
            feature_name = feature_info[2]
            factory_val = data['factory_values'][i]
            emergency_val = data['emergency_values'][i]

            print(f"   {i+1}. {feature_name} ({feature_code})")
            print(f"      구분도: {separability:.1f}")
            print(f"      공장음: {factory_val:.3f}")
            print(f"      {category}: {emergency_val:.3f}")
            print(f"      차이: {abs(factory_val - emergency_val):.3f}")

    print(f"\n💡 IMPLEMENTATION RECOMMENDATIONS:")
    print("-" * 50)

    # 최고 특징들 추출
    best_overall = []
    for category, data in category_data.items():
        best_feature = data['top_features'][0]
        best_overall.append((category, best_feature[2], best_feature[1]))

    best_overall.sort(key=lambda x: x[2], reverse=True)

    for i, (category, feature, separability) in enumerate(best_overall):
        if separability > 8.0:
            level = "🟢 EXCELLENT"
        elif separability > 6.0:
            level = "🟡 GOOD"
        else:
            level = "🟠 MODERATE"

        print(f"   {i+1}. {category}: {feature} ({separability:.1f}) - {level}")

if __name__ == "__main__":
    print("📊 Starting Feature Distribution Analysis...")

    category_best_features = {
        '화재': {
            'top_features': [
                ('rms_energy', 10.048, '에너지'),
                ('mfcc_1_mean', 9.786, 'MFCC 1번'),
                ('energy_low_mid', 8.119, '저-중주파 에너지')
            ],
            'factory_values': [0.203, 30.541, 8.819],
            'emergency_values': [0.009, -333.469, 0.740],
            'color': '#FF6B6B'
        },
        '스파크': {
            'top_features': [
                ('energy_low_mid', 8.019, '저-중주파 에너지'),
                ('energy_sub_bass', 6.633, '초저주파 에너지'),
                ('energy_mid', 6.225, '중주파 에너지')
            ],
            'factory_values': [8.819, 19.010, 2.212],
            'emergency_values': [0.604, 0.496, 0.755],
            'color': '#4ECDC4'
        },
        '가스누출': {
            'top_features': [
                ('spectral_contrast_1', 10.859, '스펙트럴 대비'),
                ('energy_low_mid', 7.664, '저-중주파 에너지'),
                ('peak_amplitude', 6.338, '피크 진폭')
            ],
            'factory_values': [19.2, 8.819, 0.928],
            'emergency_values': [31.8, 2.065, 0.511],
            'color': '#45B7D1'
        },
        '비명소리': {
            'top_features': [
                ('energy_sub_bass', 6.884, '초저주파 에너지'),
                ('energy_variability', 6.734, '에너지 변동성'),
                ('spectral_bandwidth', 6.463, '스펙트럴 대역폭')
            ],
            'factory_values': [19.010, 1.571, 848.0],
            'emergency_values': [0.585, 0.755, 1911.4],
            'color': '#96CEB4'
        }
    }

    create_feature_distribution_analysis()
    print_feature_summary(category_best_features)
    print("\n🎉 Feature analysis complete!")
    print("📊 Check the generated charts to see feature distributions and recommendations.")
