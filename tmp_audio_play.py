"""Simple blocking audio test using sounddevice.play

Usage:
  python tmp_audio_play.py [device_index]

This plays a 1s 440 Hz sine at low amplitude and exits. Use Ctrl+C to stop.
"""
import sys
import numpy as np
try:
    import sounddevice as sd
except Exception as e:
    print('sounddevice not available:', e)
    raise

def list_output_devices():
    devs = sd.query_devices()
    out = [(i, d['name'], d.get('max_output_channels', 0)) for i, d in enumerate(devs) if d.get('max_output_channels', 0) > 0]
    print('Output devices:')
    for i, name, ch in out:
        print(f'  [{i}] {name}  channels={ch}')

def play_tone(device_index=None, duration=1.0, freq=440.0, fs=44100, amp=0.05):
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    sig = amp * np.sin(2 * np.pi * freq * t)
    try:
        if device_index is not None:
            sd.play(sig, samplerate=fs, device=int(device_index))
        else:
            sd.play(sig, samplerate=fs)
        print('playing...')
        sd.wait()
        print('done')
    except KeyboardInterrupt:
        print('playback interrupted by user')
    except Exception as e:
        print('playback error:', e)

if __name__ == '__main__':
    list_output_devices()
    idx = None
    if len(sys.argv) > 1:
        try:
            idx = int(sys.argv[1])
        except Exception:
            idx = None
    print('Using device:', idx if idx is not None else 'default')
    play_tone(device_index=idx)
