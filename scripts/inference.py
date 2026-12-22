import torch
import torchaudio
import torchaudio.transforms as T
import torchaudio.functional as F
from src.modules.denoiser import Denoiser
import time

from audio_utils import load_audio, save_audio, TARGET_SR


def high_pass_filter(waveform, sample_rate):
    cutoff_freq = 20.0 # in Hz
    return F.highpass_biquad(waveform, sample_rate, cutoff_freq)

def run_inference(input_path, output_path):
    # load denoiser model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Denoiser(alpha=0.3).to(device)
    #model.load_state_dict(torch.load("models/denoiser.pth", map_location=device))
    model.eval()

    # load audio file - waveform shape: [channels, samples]
    waveform, sample_rate = load_audio(input_path)
    waveform = waveform.to(device)

    print(f"> loaded {input_path} | sample rate: {sample_rate} | shape: {waveform.shape}")

    # preprocessing (model expects 16kHz mono [batch, samples]), coonverting to mono if stereo
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # resample to 16kHz if necessary
    if sample_rate != 16000:
        resampler = T.Resample(sample_rate, 16000).to(device)
        waveform = resampler(waveform)
        print(f"> resampled to 16000Hz")

    with torch.no_grad():
        print("> processing audio...")
        # model expects [batch, samples but torchaudio gives [1, samples], so we can just pass it directly as a batch of 1
        denoised_waveform = model(waveform)

    denoised_waveform = high_pass_filter(denoised_waveform, sample_rate=sample_rate)

    # save output and ensure it's on CPU for saving
    denoised_waveform = denoised_waveform.cpu()
    save_audio(output_path, denoised_waveform, TARGET_SR)
    print(f"> successful - denoised audio saved to: {output_path}")

if __name__ == "__main__":
    # absolute paths to input and output files - TODO change to relative paths if necessary
    # INPUT_FILE = "data/noisy_testset_wav/noisy.wav"

    INPUT_FILE = "data/noisy_testset_wav/p232_254.wav"
    OUTPUT_FILE = "data/denoised/denoised_p232_254.wav"
    start = time.perf_counter()
    # Temporarily took it out of the try-except block so I can see errors properly
    run_inference(INPUT_FILE, OUTPUT_FILE)
    """try:
        run_inference(INPUT_FILE, OUTPUT_FILE)
    except Exception as e:
        print(f"> inference failed: {e}")"""
    finish = time.perf_counter()
    print(f"Time taken: {finish - start}")