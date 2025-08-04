import numpy as np
import librosa
import matplotlib.pyplot as plt
from pathlib import Path
import scipy.signal
from scipy.io import wavfile
import os

def enhance_fire_audio_characteristics():
    """화재 소리의 특성을 강화하는 전처리 시스템"""

    print("🔥 Fire Audio Enhancement System")
    print("=" * 50)

    # 화재 폴더 경로
    fire_path = r"C:\Users\djm34\OneDrive\바탕 화면\환경소리_data\화재"

    if not os.path.exists(fire_path):
        print(f"❌ Fire folder not found: {fire_path}")
        return

    # 화재 파일들 찾기
    fire_files = []
    for ext in ['.wav', '.mp3']:
        fire_files.extend(Path(fire_path).glob(f"*{ext}"))

    print(f"📁 Found {len(fire_files)} fire audio files")

    enhanced_results = []

    for i, file_path in enumerate(fire_files):
        print(f"\n🎵 Processing file {i+1}/{len(fire_files)}: {file_path.name}")

        try:
            # 원본 오디오 로드
            audio, sr = librosa.load(str(file_path), sr=16000)

            if len(audio) == 0:
                print("   ⚠️ Empty audio file, skipping...")
                continue

            print(f"   📊 Original - Length: {len(audio)/sr:.2f}s, RMS: {np.sqrt(np.mean(audio**2)):.4f}")

            # 1. 볼륨 정규화 및 증폭
            enhanced_audio = normalize_and_amplify(audio)

            # 2. 주파수 대역 강조 (화재 특성 주파수)
            enhanced_audio = enhance_fire_frequencies(enhanced_audio, sr)

            # 3. 동적 범위 압축
            enhanced_audio = dynamic_range_compression(enhanced_audio)

            # 4. 노이즈 게이트 (매우 작은 신호 제거)
            enhanced_audio = noise_gate(enhanced_audio, threshold=0.01)

            print(f"   ✅ Enhanced - RMS: {np.sqrt(np.mean(enhanced_audio**2)):.4f}")

            # 결과 저장
            enhanced_results.append({
                'filename': file_path.name,
                'original_audio': audio,
                'enhanced_audio': enhanced_audio,
                'original_rms': np.sqrt(np.mean(audio**2)),
                'enhanced_rms': np.sqrt(np.mean(enhanced_audio**2)),
                'improvement_ratio': np.sqrt(np.mean(enhanced_audio**2)) / np.sqrt(np.mean(audio**2)) if np.sqrt(np.mean(audio**2)) > 0 else 0
            })

        except Exception as e:
            print(f"   ❌ Processing failed: {e}")

    # 결과 시각화
    visualize_enhancement_results(enhanced_results)

    # 강화된 파일들 저장
    save_enhanced_files(enhanced_results, fire_path)

    return enhanced_results

def normalize_and_amplify(audio, target_rms=0.1, max_amplification=10):
    """볼륨 정규화 및 적응적 증폭"""

    current_rms = np.sqrt(np.mean(audio**2))

    if current_rms > 0:
        # 목표 RMS로 정규화
        amplification_factor = min(target_rms / current_rms, max_amplification)
        amplified_audio = audio * amplification_factor

        # 클리핑 방지
        max_val = np.max(np.abs(amplified_audio))
        if max_val > 0.95:
            amplified_audio = amplified_audio * (0.95 / max_val)

        return amplified_audio
    else:
        return audio

def enhance_fire_frequencies(audio, sr, low_freq=50, high_freq=500, gain_db=6):
    """화재 특성 주파수 대역 강조"""

    # 주파수 스펙트럼 분석
    stft = librosa.stft(audio, n_fft=2048, hop_length=512)
    magnitude = np.abs(stft)
    phase = np.angle(stft)

    # 주파수 빈 계산
    freq_bins = np.linspace(0, sr/2, magnitude.shape[0])

    # 화재 특성 주파수 대역 찾기
    freq_mask = (freq_bins >= low_freq) & (freq_bins <= high_freq)

    # 해당 대역 증폭
    gain_linear = 10 ** (gain_db / 20)
    magnitude[freq_mask] *= gain_linear

    # 역변환
    enhanced_stft = magnitude * np.exp(1j * phase)
    enhanced_audio = librosa.istft(enhanced_stft, hop_length=512)

    return enhanced_audio

def dynamic_range_compression(audio, ratio=4, threshold=0.1):
    """동적 범위 압축으로 작은 신호 강조"""

    # 신호의 절댓값
    abs_audio = np.abs(audio)

    # 임계값 초과 부분 압축
    compressed = np.where(
        abs_audio > threshold,
        threshold + (abs_audio - threshold) / ratio,
        abs_audio
    )

    # 원래 부호 복원
    compressed_audio = compressed * np.sign(audio)

    return compressed_audio

def noise_gate(audio, threshold=0.01, ratio=10):
    """노이즈 게이트로 매우 작은 신호 억제"""

    abs_audio = np.abs(audio)

    # 임계값 이하 신호 억제
    gated = np.where(
        abs_audio < threshold,
        audio / ratio,
        audio
    )

    return gated

def visualize_enhancement_results(results):
    """강화 결과 시각화"""

    if not results:
        print("No results to visualize.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Fire Audio Enhancement Results', fontsize=16, fontweight='bold')

    # 1. RMS 에너지 전후 비교
    ax1 = axes[0, 0]
    filenames = [r['filename'][:15] + '...' for r in results]
    original_rms = [r['original_rms'] for r in results]
    enhanced_rms = [r['enhanced_rms'] for r in results]

    x = np.arange(len(filenames))
    width = 0.35

    ax1.bar(x - width/2, original_rms, width, label='Original', alpha=0.7, color='red')
    ax1.bar(x + width/2, enhanced_rms, width, label='Enhanced', alpha=0.7, color='green')

    ax1.set_title('RMS Energy: Before vs After Enhancement')
    ax1.set_ylabel('RMS Energy')
    ax1.set_xticks(x)
    ax1.set_xticklabels(filenames, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 개선 비율
    ax2 = axes[0, 1]
    improvement_ratios = [r['improvement_ratio'] for r in results]

    bars = ax2.bar(filenames, improvement_ratios, color='blue', alpha=0.7)
    ax2.set_title('Enhancement Improvement Ratio')
    ax2.set_ylabel('Enhancement Factor (x times)')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)

    # 개선 비율 값 표시
    for bar, ratio in zip(bars, improvement_ratios):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{ratio:.1f}x', ha='center', va='bottom')

    # 3. 첫 번째 파일의 파형 비교
    if results:
        ax3 = axes[1, 0]
        first_result = results[0]

        time_orig = np.linspace(0, len(first_result['original_audio'])/16000, len(first_result['original_audio']))
        time_enh = np.linspace(0, len(first_result['enhanced_audio'])/16000, len(first_result['enhanced_audio']))

        ax3.plot(time_orig, first_result['original_audio'], alpha=0.7, color='red', label='Original')
        ax3.plot(time_enh, first_result['enhanced_audio'], alpha=0.7, color='green', label='Enhanced')

        ax3.set_title(f'Waveform Comparison: {first_result["filename"][:20]}...')
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Amplitude')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

    # 4. 주파수 스펙트럼 비교
    if results:
        ax4 = axes[1, 1]
        first_result = results[0]

        # 원본 스펙트럼
        stft_orig = librosa.stft(first_result['original_audio'])
        magnitude_orig = np.mean(np.abs(stft_orig), axis=1)

        # 강화된 스펙트럼
        stft_enh = librosa.stft(first_result['enhanced_audio'])
        magnitude_enh = np.mean(np.abs(stft_enh), axis=1)

        freq_bins = np.linspace(0, 8000, len(magnitude_orig))

        ax4.plot(freq_bins, magnitude_orig, alpha=0.7, color='red', label='Original')
        ax4.plot(freq_bins, magnitude_enh, alpha=0.7, color='green', label='Enhanced')

        ax4.set_title('Frequency Spectrum Comparison')
        ax4.set_xlabel('Frequency (Hz)')
        ax4.set_ylabel('Magnitude')
        ax4.set_xlim(0, 2000)  # 2kHz까지만
        ax4.legend()
        ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('fire_enhancement_results.png', dpi=300, bbox_inches='tight')
    plt.savefig('fire_enhancement_results.pdf', bbox_inches='tight')

    print("\n✅ Enhancement visualization saved:")
    print("   - fire_enhancement_results.png")
    print("   - fire_enhancement_results.pdf")

def save_enhanced_files(results, original_path):
    """강화된 오디오 파일들 저장"""

    enhanced_dir = Path(original_path).parent / "화재_강화"
    enhanced_dir.mkdir(exist_ok=True)

    print(f"\n💾 Saving enhanced files to: {enhanced_dir}")

    for result in results:
        try:
            # 강화된 파일명
            original_name = Path(result['filename']).stem
            enhanced_filename = f"{original_name}_enhanced.wav"
            enhanced_path = enhanced_dir / enhanced_filename

            # 16-bit PCM으로 저장
            audio_int16 = (result['enhanced_audio'] * 32767).astype(np.int16)
            wavfile.write(str(enhanced_path), 16000, audio_int16)

            print(f"   ✅ Saved: {enhanced_filename}")

        except Exception as e:
            print(f"   ❌ Save failed for {result['filename']}: {e}")

def print_enhancement_summary(results):
    """강화 결과 요약"""

    if not results:
        return

    print("\n" + "="*60)
    print("🔥 FIRE AUDIO ENHANCEMENT SUMMARY")
    print("="*60)

    total_files = len(results)
    avg_original_rms = np.mean([r['original_rms'] for r in results])
    avg_enhanced_rms = np.mean([r['enhanced_rms'] for r in results])
    avg_improvement = np.mean([r['improvement_ratio'] for r in results])

    print(f"📊 Processing Summary:")
    print(f"   - Total files processed: {total_files}")
    print(f"   - Average original RMS: {avg_original_rms:.4f}")
    print(f"   - Average enhanced RMS: {avg_enhanced_rms:.4f}")
    print(f"   - Average improvement: {avg_improvement:.1f}x")

    print(f"\n🎯 Individual File Results:")
    for result in results:
        print(f"   📄 {result['filename'][:30]}...")
        print(f"      Original RMS: {result['original_rms']:.4f}")
        print(f"      Enhanced RMS: {result['enhanced_rms']:.4f}")
        print(f"      Improvement: {result['improvement_ratio']:.1f}x")

    # 문제 파일 식별
    problem_files = [r for r in results if r['original_rms'] < 0.005]
    if problem_files:
        print(f"\n⚠️ Very Low Energy Files (RMS < 0.005):")
        for pf in problem_files:
            print(f"   🔴 {pf['filename']} - Original RMS: {pf['original_rms']:.4f}")

if __name__ == "__main__":
    print("🚀 Starting Fire Audio Enhancement Process...")

    # 화재 오디오 강화 실행
    results = enhance_fire_audio_characteristics()

    if results:
        # 결과 요약 출력
        print_enhancement_summary(results)

        print("\n🎉 Fire audio enhancement completed!")
        print("📁 Check the '화재_강화' folder for enhanced audio files")
        print("📊 Check fire_enhancement_results.png for visual comparison")
    else:
        print("❌ No files were processed successfully.")
