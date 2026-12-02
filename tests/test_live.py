"""Mixer logic of live.py, without audio hardware or MIDI ports."""
import numpy as np
import pytest
import soundfile as sf

from drumwizard import live
from drumwizard.kit import write_kit
from drumwizard.live import Kit, Mixer, handle_midi, load_kit, vel_gain
from drumwizard.pieces import Hit

SR = 1000   # small rate keeps the arrays readable


def const(v, n):
    return np.full(n, v, np.float32)


def kit(**notes):
    k = Kit(SR, veltrack=0.0)   # full gain at any velocity: easier sums
    for note, data in notes.items():
        k.add(int(note.lstrip("n")), data)
    return k


def raw(m, frames):
    """render() without the tanh limiter, to check exact sums."""
    return np.arctanh(np.clip(m.render(frames), -0.999999, 0.999999))


def test_overlapping_hits_add_up_instead_of_cutting_off():
    m = Mixer(kit(n36=const(0.1, 100), n38=const(0.2, 100)), master=1.0)
    m.trigger(36, 127)
    a = raw(m, 10)
    m.trigger(38, 127)
    b = raw(m, 10)
    assert np.allclose(a, 0.1) and np.allclose(b, 0.3)   # the kick keeps ringing under the snare
    m.trigger(36, 127)                                     # same note again: a second kick voice on top
    assert np.allclose(raw(m, 10), 0.4) and len(m.voices) == 3


def test_voices_end_when_their_sample_ends():
    m = Mixer(kit(n36=const(0.5, 15)), master=1.0)
    m.trigger(36, 100)
    out = np.concatenate([raw(m, 10), raw(m, 10)])
    assert np.allclose(out[:15], 0.5) and np.allclose(out[15:], 0) and m.voices == []


def test_pool_holds_at_least_16_voices_and_steals_the_oldest():
    assert live.VOICES >= 16
    m = Mixer(kit(n36=const(0.01, 1000)), voices=16, master=1.0)
    for _ in range(16):
        m.trigger(36, 127)
    m.render(1)
    assert sum(v.fade_step == 0 for v in m.voices) == 16
    oldest = min(m.voices, key=lambda v: v.age)
    m.trigger(36, 127)
    m.render(1)
    assert oldest.fade_step > 0                                   # fading out, not cut
    assert sum(v.fade_step == 0 for v in m.voices) == 16
    m.render(int(live.STEAL_FADE * SR) + 2)
    assert oldest not in m.voices and len(m.voices) == 16


def test_closed_or_pedal_hat_chokes_the_open_hat_with_a_short_fade():
    for choker in (42, 44):
        m = Mixer(kit(n46=const(0.5, 1000), n42=const(0.1, 50)), master=1.0)
        m.trigger(46, 127)
        raw(m, 20)
        m.trigger(choker, 127)
        fade = int(live.CHOKE_FADE * SR)
        out = raw(m, 20)
        hat = out - (0.1 if choker == 42 else 0.0)
        assert hat[0] < 0.5 and np.all(np.diff(hat[:fade]) <= 1e-6)   # ramps down...
        assert np.allclose(hat[fade:], 0, atol=1e-6)                 # ...and is gone within the fade
        assert all(v.note != 46 for v in m.voices)


def test_closed_hat_does_not_choke_other_pieces():
    m = Mixer(kit(n49=const(0.3, 1000), n42=const(0.1, 50)), master=1.0)
    m.trigger(49, 127)
    m.trigger(42, 127)
    assert np.allclose(raw(m, 10), 0.4)


def test_velocity_layers_and_round_robin():
    k = Kit(SR)
    soft, hard1, hard2 = const(0.1, 5), const(0.8, 5), const(0.9, 5)
    k.add(38, soft, 1, 63, 1)
    k.add(38, hard1, 64, 127, 1)
    k.add(38, hard2, 64, 127, 2)
    assert k.pick(38, 30) is soft
    assert k.pick(38, 100) is hard2 and k.pick(38, 100) is hard1   # one counter per note cycles the takes
    assert k.pick(38, 100) is hard2
    assert k.pick(40, 100) is None


def test_velocity_gain_follows_veltrack():
    assert vel_gain(127, 1.0) == 1.0 and abs(vel_gain(64, 1.0) - (64 / 127) ** 2) < 1e-9
    assert vel_gain(1, 0.0) == 1.0 and 0.4 < vel_gain(1, 0.6) < 0.41


def test_mix_is_soft_limited():
    m = Mixer(kit(n36=const(0.9, 100)), master=1.0)
    for _ in range(5):
        m.trigger(36, 127)
    out = m.render(10)
    assert np.all(np.abs(out) < 1.0) and out.dtype == np.float32


def test_midi_messages_trigger_note_ons_only():
    m = Mixer(kit(n36=const(0.1, 100)))
    handle_midi(m, [0x99, 36, 100])   # note on, channel 10
    handle_midi(m, [0x99, 36, 0])     # note on with velocity 0 = note off
    handle_midi(m, [0x89, 36, 64])    # note off
    handle_midi(m, [0xB9, 4, 90])     # hi-hat pedal CC
    assert list(m.pending) == [(36, 100)]


def test_loads_the_layered_kit_with_its_chokes(tmp_path):
    rng = np.random.default_rng(0)
    sr = 22050
    y = np.zeros(sr * 6, np.float32)
    hits = []
    for i in range(12):
        s = int(i * 0.5 * sr)
        piece = ["hihat_closed", "hihat_open", "kick"][i % 3]
        y[s:s + 2000] += rng.standard_normal(2000).astype(np.float32) * (0.2 + 0.06 * i)
        hits.append(Hit(i * 0.5, piece, 30 + 8 * i, s, s + int(0.5 * sr)))
    write_kit(y, sr, hits, tmp_path / "kit")
    k = load_kit(tmp_path / "kit")
    assert k.sr == sr and set(k.layers) == {36, 42, 46}
    assert 42 in k.chokes[46] and k.veltrack == live.KIT_VELTRACK
    assert sum(len(l[2]) for l in k.layers[36]) >= 2
    m = Mixer(k)
    m.trigger(46, 100)
    m.render(64)
    m.trigger(42, 100)
    m.render(int(live.CHOKE_FADE * sr) + 64)
    assert [v.note for v in m.voices] == [42]


def test_loads_a_plain_samples_folder(tmp_path):
    sf.write(tmp_path / "kick.wav", np.ones(100, np.float32) * 0.5, 44100)
    sf.write(tmp_path / "snare.wav", np.ones(100, np.float32) * 0.5, 22050)   # resampled to the kit rate
    (tmp_path / "notes.txt").write_text("x")
    k = load_kit(tmp_path)
    assert set(k.layers) == {36, 38} and k.sr == 44100 and k.veltrack == live.SINGLE_VELTRACK
    assert abs(len(k.pick(38, 100)) - 200) <= 1
    with pytest.raises(ValueError):
        load_kit(tmp_path / "nothing_here")


class FakeSD:
    """Just enough of sounddevice: MME default (44.1k), ASIO that fails to open, WASAPI at 48k."""
    def __init__(self, fail=("ASIO",)):
        self.apis = [{"name": "MME", "default_output_device": 0}, {"name": "ASIO", "default_output_device": 1},
                     {"name": "Windows WASAPI", "default_output_device": 2}]
        self.devs = [{"index": 0, "default_samplerate": 44100.0, "hostapi": 0}, {"index": 1, "default_samplerate": 48000.0, "hostapi": 1},
                     {"index": 2, "default_samplerate": 48000.0, "hostapi": 2}]
        self.fail, self.opened = fail, []
        sd = self

        class OutputStream:
            def __init__(self, device, samplerate, blocksize, callback, **kw):
                if sd.apis[sd.devs[device if device is not None else 0]["hostapi"]]["name"] in sd.fail:
                    raise RuntimeError("Invalid sample rate")
                self.device, self.samplerate, self.blocksize, self.callback = device, samplerate, blocksize, callback
                sd.opened.append(self)

            def start(self):
                pass
        self.OutputStream = OutputStream

    def query_hostapis(self, i=None):
        return self.apis if i is None else self.apis[i]

    def query_devices(self, device=None, kind=None):
        return self.devs[device if isinstance(device, int) else 0]


def test_output_prefers_low_latency_apis_and_falls_back_when_one_fails():
    sd = FakeSD()
    assert [c[2] for c in live.output_candidates(sd)] == ["ASIO", "Windows WASAPI", "default"]
    k = kit(n36=const(0.5, 1000))
    m = Mixer(k, master=1.0)
    stream, name = live.open_output(sd, k, m, 64)
    assert name == "Windows WASAPI" and stream.samplerate == 48000 and stream.blocksize == 64
    assert k.sr == 48000 and len(k.pick(36, 100)) == 48000   # kit resampled to the device rate
    m.trigger(36, 127)
    buf = np.zeros((64, 1), np.float32)
    stream.callback(buf, 64, None, None)                      # the callback fills the block from the mixer
    assert abs(float(buf.mean()) - np.tanh(0.5)) < 0.03   # (resampler ripple at the edge of the step)


def test_output_api_and_device_can_be_forced():
    sd = FakeSD(fail=())
    assert [c[2] for c in live.output_candidates(sd, api="asio")] == ["ASIO"]
    assert [c[2] for c in live.output_candidates(sd, api="mme")] == ["MME"]          # opt-in APIs work when named
    assert live.output_candidates(sd, device=2) == [(2, 48000, "Windows WASAPI")]
    with pytest.raises(RuntimeError):
        live.open_output(FakeSD(fail=("ASIO",)), kit(n36=const(0.5, 10)), Mixer(kit(n36=const(0.5, 10))), 64, api="asio")
