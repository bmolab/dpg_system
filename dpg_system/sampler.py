import numpy as np
import threading
import queue
import sounddevice as sd
from dpg_system import audio_watchdog
import os
import sys
try:
    import soundfile
except ImportError:
    soundfile = None
try:
    import torchaudio
except ImportError:
    torchaudio = None

class Sample:
    def __init__(self, data, volume=1.0, loop=False, loop_start=0, loop_end=-1, crossfade_frames=0, pitch=1.0, sample_start=0, sample_end=-1, sample_rate=None):
        # The rate the frames were recorded at, or None for "the engine's".
        # Frames are never resampled: a voice folds this rate over its own
        # into its pitch, so loop points and positions stay in file frames
        # and a 48 kHz file plays at 48 kHz speed on a 44.1 kHz engine.
        self.sample_rate = sample_rate
        # Allow passing path or array
        if isinstance(data, str):
            self.data = self._load_file(data)
        else:
            self.data = data

        self.default_volume = volume
        self.loop = loop
        self.loop_start = loop_start

        # If loop_end is -1 or greater than length, set to length
        if loop_end < 0 or loop_end > len(self.data):
            self.loop_end = len(self.data)
        else:
            self.loop_end = loop_end

        # Ensure loop_end is at least loop_start + 1, but never beyond the data
        self.loop_end = max(self.loop_end, self.loop_start + 1)
        self.loop_end = min(self.loop_end, len(self.data))


        self.sample_start = sample_start
        if sample_end < 0 or sample_end > len(self.data):
             self.sample_end = len(self.data)
        else:
             self.sample_end = max(sample_end, sample_start + 1)
             
        self.crossfade_frames = min(crossfade_frames, self.loop_end - self.loop_start)
        self.default_pitch = pitch
    
    def _load_file(self, filepath):
        if not os.path.exists(filepath):
            # Return silence or throw? Let's return a small silent buffer to avoid crashes
            print(f"File not found: {filepath}")
            return np.zeros((1024, 2), dtype=np.float32)
        # soundfile first: torchaudio >= 2.9 decodes through torchcodec, which
        # needs a working FFmpeg even for plain WAVs
        if soundfile is not None:
            try:
                arr, sample_rate = soundfile.read(filepath, dtype='float32', always_2d=True)
                self.sample_rate = int(sample_rate)
                return arr
            except Exception:
                pass
        try:
            waveform, sample_rate = torchaudio.load(filepath)
            if not waveform.is_cpu:
                waveform = waveform.cpu()
            self.sample_rate = int(sample_rate)
            # Convert (C, N) to (N, C)
            arr = waveform.numpy().T
            return arr
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return np.zeros((1024, 2), dtype=np.float32)

class Grain:
    def __init__(self, start_sample_idx, duration_samples, pitch, amp, pan=0.5):
        self.start_idx = start_sample_idx # Index in source sample
        self.current_idx = float(start_sample_idx)
        self.duration = duration_samples
        self.age = 0
        self.pitch = pitch
        self.amp = amp
        self.pan = pan
        self.active = True

class Voice:
    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        self.active = False
        # True while a sampler node's signal outlets are patched into the
        # synth graph: the graph renders this voice (VoiceTapUnit) and the
        # engine's own mix leaves it out.
        self.routed = False
        # The VoiceTapUnit of the sampler node that last claimed this voice
        # (None if unclaimed). Sampler nodes' default voice ranges overlap,
        # so a tap only routes and renders the voices it owns.
        self.owner = None
        self.sample = None
        self.position = 0.0
        self.looping = False
        
        # Gain / Envelope
        self.current_gain = 0.0
        self.target_gain = 0.0
        self.envelope_val = 0.0
        self.target_envelope = 0.0
        
        # Pitch, in file frames per output frame. The user's pitch is
        # multiplied by the sample's rate over the engine's (see Sample).
        self.current_pitch = 1.0
        self.target_pitch = 1.0
        self._rate_ratio = 1.0
        
        # Envelope Params
        self.attack_s = 0.0
        self.decay_s = 0.0
        self.decay_curve = 1.0
        
        # Loop State
        self.loop_start = 0
        self.loop_end = 0
        self.play_start = 0
        self.play_end = 0
        self.crossfade_frames = 0
            # Command Queue for Thread Safety
        self._command_queue = queue.SimpleQueue()
        
        # Granular State
        self.granular_mode = False
        self.grains = [] # List of active Grain objects
        self.time_since_last_grain = 0.0
        
        # Granular Params
        self.grain_density = 10.0 # Grains per second
        self.grain_dur = 0.1 # seconds
        self.grain_pos = 0.0 # 0..1 normalized position in sample
        self.grain_pitch = 1.0
        self.grain_jitter_pos = 0.0
        self.grain_jitter_pitch = 0.0
        self.grain_jitter_dur = 0.0
        self.grain_env_shape = "hann"
        
        # Scratch Params
        self.scratch_target = 0.0
        self.scratch_max_vel = 1.0
        self.scratch_accel = 1.0
        self.scratch_mode = False
        self.scratch_threshold = 0.15
        self.scratch_exponent = 2.0
    
    # --- Public API (Main Thread) ---
    
    def trigger(self, sample, volume=None, pitch=None, mode=None, start_pos=None):
        """Queue a trigger command."""
        self._command_queue.put({
            "type": "trigger",
            "sample": sample,
            "volume": volume,
            "pitch": pitch,
            "mode": mode,
            "start_pos": start_pos
        })

    def release(self):
        """Queue a release command."""
        self._command_queue.put({"type": "release"})

    def set_volume(self, volume):
        self._command_queue.put({"type": "set_param", "param": "volume", "value": volume})

    def set_pitch(self, pitch):
        self._command_queue.put({"type": "set_param", "param": "pitch", "value": pitch})
        
    def set_envelope(self, attack, decay, curve=1.0):
        self._command_queue.put({
            "type": "set_envelope",
            "attack": attack,
            "decay": decay,
            "curve": curve
        })

    def set_loop_window(self, loop, loop_start, loop_end, crossfade_frames):
        self._command_queue.put({
            "type": "set_loop",
            "loop": loop,
            "start": loop_start,
            "end": loop_end,
            "crossfade": crossfade_frames
        })

    def set_playback_range(self, start, end):
        self._command_queue.put({
            "type": "set_range",
            "start": start,
            "end": end
        })

    def set_granular_params(self, density, duration, jitter_pos, jitter_pitch, jitter_dur):
        self._command_queue.put({
            "type": "set_granular",
            "density": density,
            "dur": duration,
            "j_pos": jitter_pos,
            "j_pitch": jitter_pitch,
            "j_dur": jitter_dur
        })

    def set_grain_position(self, pos):
        self._command_queue.put({"type": "set_grain_pos", "pos": pos})

    def set_scratch_target(self, pos):
        self._command_queue.put({"type": "set_scratch_target", "pos": pos})

    def set_scratch_params(self, max_vel, accel):
        self._command_queue.put({"type": "set_scratch_params", "max_vel": max_vel, "accel": accel})
        
    def set_scratch_tuning(self, threshold, exponent):
        self._command_queue.put({"type": "set_scratch_tuning", "threshold": threshold, "exponent": exponent})
        
    def set_mode(self, mode):
        # mode: 'normal' or 'granular'
        self._command_queue.put({"type": "set_mode", "mode": mode})
        
    # --- Audio Thread Processing ---

    def _process_commands(self):
        # print("DEBUG: Processing commands...", flush=True)
        while not self._command_queue.empty():
            # print("DEBUG: Getting command...", flush=True)
            try:
                cmd = self._command_queue.get_nowait()
            except queue.Empty:
                break
            # print(f"DEBUG: Got command {cmd['type']}", flush=True)
            t = cmd["type"]
            
            if t == "set_scratch_target":
                self.scratch_target = cmd["pos"]
            elif t == "set_scratch_params":
                self.scratch_max_vel = cmd["max_vel"]
                self.scratch_accel = cmd["accel"]
            elif t == "set_scratch_tuning":
                self.scratch_threshold = cmd["threshold"]
                self.scratch_exponent = cmd["exponent"]
            
            if t == "trigger":
                if "mode" in cmd and cmd["mode"] is not None:
                     self.granular_mode = (cmd["mode"] == "granular")
                     self.scratch_mode = (cmd["mode"] == "scratch")

                sample = cmd["sample"]
                self.sample = sample
                self.looping = sample.loop
                
                target_vol = cmd["volume"] if cmd["volume"] is not None else sample.default_volume
                self.target_gain = target_vol
                
                # Reset envelope if re-triggering hard, or legacy behavior
                if not self.active:
                    self.current_gain = self.target_gain
                    self.envelope_val = 0.0 if self.attack_s > 0 else 1.0
                
                self.target_envelope = 1.0
                self.active = True
                
                p = cmd["pitch"] if cmd["pitch"] is not None else sample.default_pitch
                rate = getattr(sample, 'sample_rate', None)
                self._rate_ratio = float(rate) / float(self.sample_rate) if rate else 1.0
                p = p * self._rate_ratio
                self.target_pitch = p
                # Snap pitch on trigger? Or glide? usually snap
                self.current_pitch = p 
                self.prev_pitch = p 
                
                self.loop_start = sample.loop_start
                self.loop_end = sample.loop_end
                self.crossfade_frames = sample.crossfade_frames
                self.loop_start = sample.loop_start
                self.loop_end = sample.loop_end
                
                # Sanity check loop
                if self.loop_end > len(self.sample.data): self.loop_end = len(self.sample.data)
                if self.loop_start < 0: self.loop_start = 0
                if self.loop_start >= self.loop_end: 
                    self.loop_start = 0
                    self.loop_end = len(self.sample.data)

                self.crossfade_frames = sample.crossfade_frames
                
                # Sanity check crossfade
                loop_len = self.loop_end - self.loop_start
                if self.crossfade_frames > loop_len: self.crossfade_frames = loop_len
                if self.crossfade_frames < 0: self.crossfade_frames = 0
                if self.loop_end - self.crossfade_frames < 0:
                     self.crossfade_frames = self.loop_end

                self.play_start = sample.sample_start
                self.play_end = sample.sample_end
                
                # Sanity check play range
                if self.play_end > len(self.sample.data): self.play_end = len(self.sample.data)
                if self.play_start < 0: self.play_start = 0
                
                # Clamp position
                start_pos = cmd.get("start_pos")
                if start_pos is not None:
                    self.position = float(max(self.play_start, min(start_pos, self.play_end - 1)))
                else:
                    self.position = float(self.play_start)
                
                # Reset Granular State
                self.grains = []
                self.time_since_last_grain = 0.0
                
            elif t == "release":
                self.target_envelope = 0.0
                
            elif t == "set_param":
                if cmd["param"] == "volume":
                    self.target_gain = cmd["value"]
                elif cmd["param"] == "pitch":
                    self.target_pitch = cmd["value"] * self._rate_ratio
                    
            elif t == "set_envelope":
                self.attack_s = cmd["attack"]
                self.decay_s = cmd["decay"]
                self.decay_curve = cmd["curve"]
                
            elif t == "set_loop":
                self.looping = cmd["loop"]
                self.loop_start = cmd["start"]
                self.loop_end = cmd["end"]
                self.crossfade_frames = cmd["crossfade"]
                
                # Sanity check loop
                if self.sample:
                     if self.loop_end > len(self.sample.data): self.loop_end = len(self.sample.data)
                     if self.loop_start < 0: self.loop_start = 0
                     if self.loop_start >= self.loop_end: 
                         self.loop_start = 0
                         self.loop_end = len(self.sample.data)

                     loop_len = self.loop_end - self.loop_start
                     if self.crossfade_frames > loop_len: self.crossfade_frames = loop_len
                     if self.crossfade_frames < 0: self.crossfade_frames = 0
                     if self.loop_end - self.crossfade_frames < 0:
                         self.crossfade_frames = self.loop_end
            
            elif t == "set_range":
                self.play_start = cmd["start"]
                self.play_end = cmd["end"]
                # If current position is out of new range?
                # Usually we let it play until loop or end, but if strictly enforcing:
                # if self.position < self.play_start: self.position = float(self.play_start)
                # if self.position >= self.play_end: ... handle later
                
            elif t == "set_granular":
                self.grain_density = cmd["density"]
                self.grain_dur = cmd["dur"]
                self.grain_jitter_pos = cmd["j_pos"]
                self.grain_jitter_pitch = cmd["j_pitch"]
                self.grain_jitter_dur = cmd["j_dur"]
                
            elif t == "set_grain_pos":
                # A NaN or inf would make every grain's start index unusable
                # and throw in the audio thread; keep the last good position.
                try:
                    pos = float(cmd["pos"])
                except (TypeError, ValueError):
                    pos = float('nan')
                if np.isfinite(pos):
                    self.grain_pos = pos

            elif t == "set_scratch_target":
                self.scratch_target = cmd["pos"]

            elif t == "set_scratch_params":
                self.scratch_max_vel = cmd["max_vel"]
                self.scratch_accel = cmd["accel"]
                
            elif t == "set_mode":
                self.granular_mode = (cmd["mode"] == "granular")
                self.scratch_mode = (cmd["mode"] == "scratch")
    
    def _process_granular(self, frames, channels):
        if self.sample is None: 
            return np.zeros((frames, channels), dtype=np.float32)

        out = np.zeros((frames, channels), dtype=np.float32)
        
        # 1. Spawn Grains
        samples_per_second = self.sample_rate
        
        # --- Envelope Logic (Granular needs to respect release) ---
        # Duplicate/Refactor simple envelope logic here or just use current_gain/target_envelope?
        # release() sets target_envelope = 0.0.
        # trigger() set target_envelope = 1.0.
        # We need to smooth self.envelope_val towards self.target_envelope.
        
        start_env = self.envelope_val
        target = self.target_envelope
        
        env_curve = np.ones(frames, dtype=np.float32) * start_env
        
        # Simple Linear envelope moving logic per block
        # For granular active voices, usually attack is instant or ignored, but release is key.
        # Let's effectively use a "release time" if defined, or default short release.
        # self.decay_s is used for release in standard mode (simplification).
        
        release_s = max(0.05, self.decay_s) # Min release time
        release_step = 1.0 / (release_s * self.sample_rate)

        # For Attack
        # If attack_s is 0, we jump instantly? 
        # But we need smooth transition if moving from 0.0 to 1.0
        # If attack_s is 0, make it very fast (e.g. 1 sample or instant)
        if self.attack_s <= 0.001:
             attack_step = 1.0
        else:
             attack_step = 1.0 / (self.attack_s * self.sample_rate)
        
        if target < start_env: # Releasing
            # Linear step using release_step
            steps = np.arange(1, frames + 1, dtype=np.float32) * release_step
            
            # ... (Existing Decay Curve Logic using release_s/coeff) ...
            # Wait, my previous edit for Decay Curve logic used multiplicative coeff derived from release_s.
            # I must preserve that.
            
            if target == 0.0:
                 eff_release = release_s / self.decay_curve
                 if eff_release < 0.001: eff_release = 0.001
                 n_samples = eff_release * self.sample_rate
                 coeff = np.power(0.01, 1.0/n_samples)
                 decay_curve_block = np.power(coeff, np.arange(1, frames+1))
                 env_curve = np.maximum(start_env * decay_curve_block, 0.0)
                 self.envelope_val = env_curve[-1]
            else:
                 env_curve = np.maximum(start_env - steps, target)
                 self.envelope_val = env_curve[-1]

            # If we hit 0 and target is 0, de-activate
            if self.envelope_val <= 0.001 and target == 0.0:
                self.active = False
                self.envelope_val = 0.0
                
        elif target > start_env: # Attacking
             # Use attack_step
             steps = np.arange(1, frames + 1, dtype=np.float32) * attack_step
             env_curve = np.minimum(start_env + steps, target)
             self.envelope_val = env_curve[-1]
        else:
             env_curve[:] = start_env

        # --- Spawning Logic ---
        # Only spawn if envelope > 0 (or we are active)
        if self.grain_density > 0 and self.envelope_val > 0:
            samples_per_grain = samples_per_second / self.grain_density
            self.time_since_last_grain += frames
            
            # How many grains to spawn this block?
            # Basic periodic spawning with jitter could be implemented here.
            # Simplified: spawn if time > threshold
            while self.time_since_last_grain >= samples_per_grain:
                self.time_since_last_grain -= samples_per_grain
                
                # Create Grain
                # Position Jitter
                pos_jit = 0.0
                if self.grain_jitter_pos > 0.0001:
                    pos_jit = (np.random.random() - 0.5) * 2.0 * self.grain_jitter_pos
                
                # Contain the position: the centre is held to 0..1 (never
                # wrapped -- wrapping sent 1.0 to the START of the sample and
                # made overshoots sweep through it again), and jitter that
                # would cross an end is reflected back inside.
                raw_pos = min(max(self.grain_pos, 0.0), 1.0) + pos_jit
                if raw_pos < 0.0:
                    raw_pos = -raw_pos
                if raw_pos > 1.0:
                    raw_pos = 2.0 - raw_pos
                actual_pos = min(max(raw_pos, 0.0), 1.0)

                # Pitch Jitter
                actual_pitch = self.target_pitch * self.grain_pitch
                if self.grain_jitter_pitch > 0.0001:
                    pitch_jit = (np.random.random() - 0.5) * 2.0 * self.grain_jitter_pitch
                    actual_pitch *= (1.0 + pitch_jit)
                if actual_pitch < 0.01: actual_pitch = 0.01
                
                # Duration Jitter
                actual_dur_s = self.grain_dur
                if self.grain_jitter_dur > 0.0001:
                    dur_jit = (np.random.random() - 0.5) * 2.0 * self.grain_jitter_dur
                    actual_dur_s = max(0.001, self.grain_dur + dur_jit)
                
                dur_samples = int(actual_dur_s * self.sample_rate)

                # Map actual_pos (0..1) into play_start..play_end so the whole
                # grain fits: 1.0 is the last grain-length of the range, not a
                # grain starting at the very end and reading off into silence.
                p_start = self.play_start
                p_end = self.play_end
                # Safety checks
                if p_end < 0 or p_end > len(self.sample.data): p_end = len(self.sample.data)
                if p_start < 0: p_start = 0
                if p_start >= p_end:
                     p_start = 0
                     p_end = len(self.sample.data)

                grain_span = int(np.ceil(dur_samples * actual_pitch)) + 1
                usable = max(0, (p_end - p_start) - grain_span)
                start_idx = p_start + int(actual_pos * usable)

                # Amp (inherited from Voice target gain for now)
                # We apply master gain to grains? 
                # Or do we apply envelope to the OUTPUT?
                # Applying current master envelope to new grains only means old grains keep ringing (natural release).
                # Applying master envelope to OUTPUT means hard choke.
                # Standard release: Stop Spawning, let ring OR fade out everything.
                # User expects "stop". Usually fade out.
                # Let's apply target_gain to grain amplitude (volume slider).
                # And apply the valid 'env_curve' to the mixed output?
                # or spawn amplitude?
                
                # If we apply to spawn amplitude only: existing clouds will ring out. Natural.
                # But 'active=False' might kill it prematurely in nodes?
                # If active=False, node drops voice.
                # We need to ensure we don't return 0 until grains die?
                
                # Decision: Apply volume (sliders) to Grain Amp.
                # Apply Release Envelope to Grain Amp spawning? 
                # YES -> If releasing, new grains are quieter? No that's weird.
                # Standard poly synth: Envelope applies to the whole voice sum.
                
                amp = self.target_gain 
                
                g = Grain(start_idx, dur_samples, actual_pitch, amp)
                self.grains.append(g)
                
        # 2. Process Grains
        active_grains = []
        sample_data = self.sample.data
        slen = len(sample_data)
        
        # We need to mix grains.
        # Vectorizing this is hard because each grain has different pitch/pos.
        # We will iterate grains. For high density, this might be slow in Python.
        # Optimization: use small blocks or C++ extension (not available).
        # We will try to rely on numpy slicing where possible.
        
        # Pre-calculate linear ramp for volume smoothing if needed, 
        # but grains are usually short enough that per-grain env is key.
        
        for g in self.grains:
            if not g.active: continue
            
            # Calculate how many output frames we can generate from this grain
            # This depends on grain duration remaining vs block size
            
            remaining = g.duration - g.age
            if remaining <= 0:
                continue
                
            n_frames = min(frames, remaining)
            
            # Simple Playback: linear interp lookups based on pitch
            pitch = g.pitch
            
            # Indices in grain timeline (0..n_frames)
            t_grain = np.arange(n_frames, dtype=np.float32)
            
            # Indices in sample
            # current_idx + (0..n)*pitch
            sample_indices = g.current_idx + t_grain * pitch
            
            # Wrap or clamp? Grains usually clamp or silence at end.
            # Let's wrap for loop-like texture or just clamp?
            # Standard granular often plays past loop points or silence.
            # We will use modulo if we want "loop" mode, but usually standard sample playback.
            # Safe read:
            
            # Integer parts and alpha
            idx_int = sample_indices.astype(int)
            alpha = sample_indices - idx_int
            if sample_data.ndim > 1: alpha = alpha[:, np.newaxis] # broadcast for stereo
            
            # Check bounds
            # Efficient masking is hard with wrapping.
            # Let's clamp to safe range, fade out at edges if needed?
            # Creating a mask for valid indices
            valid_mask = (idx_int >= 0) & (idx_int < slen - 1)
            
            # If pitch is high, valid_mask might be sparse.
            # If we assume sample is long enough...
            
            # Fetch samples - use clip to avoid crash, mask later
            idx_safe = np.clip(idx_int, 0, slen - 2)
            s0 = sample_data[idx_safe]
            s1 = sample_data[idx_safe + 1]
            
            chunk = s0 * (1.0 - alpha) + s1 * alpha
            
            # Apply mask (silence OOB)
            valid_mask_bc = valid_mask
            if sample_data.ndim > 1: valid_mask_bc = valid_mask[:, np.newaxis]
            chunk *= valid_mask_bc
            
            # Grain Envelope (Hann window usually)
            # Global time for this chunk: g.age .. g.age + n_frames
            # Normalized time: age / duration
            t_norm = (g.age + t_grain) / g.duration
            
            # Hann: 0.5 * (1 - cos(2*pi*t))
            # optimization: pre-calc window? or just compute
            env = 0.5 * (1.0 - np.cos(2.0 * np.pi * t_norm))
            
            if sample_data.ndim > 1: env = env[:, np.newaxis]
            
            chunk *= env
            chunk *= g.amp
            
            # Add to output
            # If grain is shorter than frame?, n_frames handles it.
            # We add to out[0:n_frames]
            out[:n_frames] += chunk
            
            # Update Grain State
            g.age += n_frames
            g.current_idx += n_frames * pitch
            
            if g.age < g.duration:
                active_grains.append(g)
        
        self.grains = active_grains
        
        # Apply Master Envelope to Output. `out` is (frames, channels) even
        # for one channel, so the curve always needs its channel axis.
        out *= env_curve[:, np.newaxis]
            
        return out

    def process(self, frames, channels):
        # 1. Process Commands
        self._process_commands()
        
        if self.granular_mode:
            return self._process_granular(frames, channels)

        if self.scratch_mode and self.active:
            # Non-linear Adaptive Stiffness (Quadratic Curve)
            # Goals: 
            # 1. Extreme smoothness for small errors (jitter filtering)
            # 2. Rapid response for large errors (snap)
            
            base_omega = max(0.1, self.scratch_accel)
            
            dist_s = (self.scratch_target - self.position) / self.sample_rate
            abs_dist = abs(dist_s)
            
            # Threshold for "large" movement (seconds)
            threshold = self.scratch_threshold
            
            # Normalized error ratio
            ratio = abs_dist / max(0.001, threshold)
            
            # Non-linear Response
            # Small ratio -> Very small scale
            # Large ratio -> Scale ramps up fast
            scale = pow(ratio, self.scratch_exponent)
            
            # Clamp scale
            # Min: 0.05 (Very loose/smooth)
            # Max: 1.5 (Boosted responsiveness for large jumps)
            scale = np.clip(scale, 0.05, 1.5)
            
            omega_n = base_omega * scale
            
            k = omega_n * omega_n
            c = 2 * omega_n
            
            # Current velocity (pitch)
            current_v = self.current_pitch
            
            # Spring Force
            accel = k * dist_s - c * current_v
            
            dt = frames / self.sample_rate
            new_v = current_v + accel * dt
            
            # Clamp velocity
            new_v = np.clip(new_v, -self.scratch_max_vel, self.scratch_max_vel)
            
            self.target_pitch = new_v
        
        # ... existing code ...
        
        # inside loop
        # ...


        if not self.active or self.sample is None:
            return np.zeros((frames, channels), dtype=np.float32)

        # Auto-Release Check
        # If not looping and we are active (not already releasing)
        if not self.looping and not self.scratch_mode and self.target_envelope > 0.0:
            remaining_frames = self.play_end - self.position
            # Account for pitch?
            # If pitch > 1.0, we traverse samples faster, so we need "more" remaining frames?
            # No, if pitch=2.0, we eat 2 samples per output frame.
            # Decay time is in Seconds (output time).
            # Output frames needed for decay: decay_s * sample_rate
            # Input samples needed for that many output frames: (decay_s * sample_rate) * pitch
            
            output_decay_frames = self.decay_s * self.sample_rate
            input_decay_samples = output_decay_frames * self.current_pitch
            
            if remaining_frames <= input_decay_samples:
                self.target_envelope = 0.0

        # 2. Update Gain (Linear Smoothing)
        if self.current_gain != self.target_gain:
            gain_curve = np.linspace(self.current_gain, self.target_gain, frames, dtype=np.float32)
            self.current_gain = self.target_gain
        else:
            gain_curve = self.current_gain

        # 3. Update Pitch (Linear Smoothing)
        if abs(self.current_pitch - self.target_pitch) > 0.0001:
            pitch_curve = np.linspace(self.current_pitch, self.target_pitch, frames, dtype=np.float32)
            self.current_pitch = self.target_pitch
        else:
            pitch_curve = np.full(frames, self.current_pitch, dtype=np.float32)

        # 4. Update Envelope (Attack/Decay)
        # Using a simpler state approach for block processing
        env_curve = np.empty(frames, dtype=np.float32)
        
        start_env = self.envelope_val
        target = self.target_envelope
        
        # If we need to execute attack/decay logic per sample or linearly over block?
        # Linear over block is standard for control rate, but lets try to be accurate to physics
        
        curr = start_env
        
        # Calculate rates
        attack_step = 0.0
        if self.attack_s > 0:
            attack_step = 1.0 / (self.attack_s * self.sample_rate)
            
        decay_step = 0.0
        if self.decay_s > 0:
            decay_step = 1.0 / (self.decay_s * self.sample_rate)
            
        # Unroll a bit for numpy speed? Or just use linspace if monotonic?
        # Since target doesn't change mid-block (commands processed at start), the direction is constant
        
        if target > curr: # Attacking
            if attack_step > 0:
                steps = np.arange(1, frames + 1, dtype=np.float32) * attack_step
                env_curve = np.minimum(curr + steps, 1.0)
                self.envelope_val = env_curve[-1]
            else:
                env_curve[:] = 1.0
                self.envelope_val = 1.0
        elif target < curr: # Decaying
            if decay_step > 0:
                steps = np.arange(1, frames + 1, dtype=np.float32) * decay_step
                env_curve = np.maximum(curr - steps, 0.0)
                self.envelope_val = env_curve[-1]
            else:
                env_curve[:] = 0.0
                self.envelope_val = 0.0
        else:
            env_curve[:] = curr

        # Apply built-in curve to decay only? 
        # The user requested decay curve.
        # If active (target=1.0), we are in attack or sustain.
        # If releasing (target=0.0), we are in decay.
        if self.target_envelope == 0.0:
             # Apply power curve
             if self.decay_curve != 1.0:
                 np.power(env_curve, self.decay_curve, out=env_curve)

        # Check for silence end
        if self.target_envelope == 0.0 and self.envelope_val <= 0.0001:
            self.active = False
            # Check if whole block is practically silent
            if np.all(env_curve < 0.0001):
                return np.zeros((frames, channels), dtype=np.float32)

        # 5. Render Audio
        # We need to render with variable pitch.
        # pitch_curve tells us the step size per sample.
        
        # We can implement a simplified loop here that handles variable pitch.
        # Or just use the average pitch for chunking if variation is small?
        # "Zipper noise" comes from step changes. Linear ramp solves it.
        # But complex resampling with per-sample pitch is expensive in python.
        # We will iterate in chunks where pitch is roughly constant, 
        # OR we can just use the per-sample index additions.
        
        output = np.zeros((frames, channels), dtype=np.float32)
        sample_data = self.sample.data
        
        # We can't easily vectorise "variable stride" accumulation purely with simple numpy indexing
        # without `add.accumulate`.
        
        # Calculate sample indices
        # current_pos + cumsum(pitch_curve)
        
        pitch_cumsum = np.cumsum(pitch_curve)
        sample_indices = self.position + pitch_cumsum
        
        # Make sure we update position for next block
        self.position = sample_indices[-1]
        
        # Now we have the raw indices into the sample buffer.
        # We need to handle looping and wrapping.
        # This is the tricky part with vectorized wrapping.
        
        # Since handling wrapping for *every* sample in a vectorized way with variable pitch and arbitrary loop points is complex,
        # we might fallback to the chunked approach if pitch is constant, or accept a bit of slowness.
        # However, the user snippet used a `while` loop with chunks. This is good.
        # Let's adapt that checks logic but use `pitch_curve`.
        
        # Optimization: If pitch is constant (often), used simple chunking.
        # If pitch is changing, it's a transient frame.
        
            
        # RESET position tracking for the loop
        current_pos = self.position - pitch_cumsum[-1] # Start of block
        
        processed = 0
        out_buf = np.zeros((frames, channels), dtype=np.float32)
        
        while processed < frames:
            # Determine pitch for this segment (use average or start?)


            # Determines pitch for this segment
            # If we are ramping, pitch is `pitch_curve[processed]`.
            
            p = pitch_curve[processed]
            # Avoid division by zero
            if abs(p) < 0.0001: p = 0.0001 # Or handle 0 explicitly?
            
            # Determine effective end for this segment
            limit = self.play_end
            start_limit = self.play_start
            
            if self.looping:
                 # If looping, we wrap at loop_end / loop_start
                 limit = len(sample_data) 
            
            effective_end = self.loop_end if self.looping else limit
            effective_start = self.loop_start if self.looping else start_limit
            
            dist = 0
            forced_indices = False
            
            if p > 0:
                dist = effective_end - current_pos
                if dist <= 0:
                     if self.looping:
                         # Wrap
                         current_pos = float(self.loop_start) + (current_pos - self.loop_end)
                         current_pos = max(float(self.loop_start), min(current_pos, float(self.loop_end)-0.001))
                         dist = effective_end - current_pos
                     elif self.scratch_mode:
                         # Park at end
                         current_pos = float(effective_end - 0.001)
                         chunk_len = frames - processed
                         forced_indices = True
                     else:
                         self.active = False
                         break
            else:
                # Playing backwards
                dist = current_pos - effective_start
                if dist <= 0:
                     if self.looping:
                         # Wrap (backwards passes start -> goes to end)
                         current_pos = float(self.loop_end) - (self.loop_start - current_pos)
                         current_pos = max(float(self.loop_start), min(current_pos, float(self.loop_end)-0.001))
                         dist = current_pos - effective_start
                     elif self.scratch_mode:
                         # Park at start
                         current_pos = float(effective_start)
                         chunk_len = frames - processed
                         forced_indices = True
                     else:
                         self.active = False
                         break
            
            # How many frames fit in this dist?
            if not forced_indices:
                if abs(p) < 0.0001:
                    # p is nearly 0. We hold position.
                    chunk_len = frames - processed
                else:
                    if self.scratch_mode and dist <= 0.001:
                         chunk_len = frames - processed
                    else:
                        chunk_len = int(abs(dist) / abs(p))
                
                chunk_len = max(1, chunk_len)
                chunk_len = min(frames - processed, chunk_len)
                
                # Normal calculation
                p_slice = pitch_curve[processed : processed + chunk_len]
                valid_indices = np.concatenate(([0.0], np.cumsum(p_slice)[:-1])) + current_pos
            else:
                # Forced constant indices (Parked)
                valid_indices = np.full(chunk_len, current_pos)
                p_slice = np.zeros(chunk_len)
            
            # Check bounds for safety (overshoot prevention)
            if not forced_indices and p > 0:
                overshoot = valid_indices >= effective_end
                if np.any(overshoot):
                    cut = np.argmax(overshoot)
                    if cut == 0:
                        if self.scratch_mode:
                             chunk_len = frames - processed
                             valid_indices = np.full(chunk_len, effective_end - 0.001)
                             # Adjust p_slice to be consistent? Not strictly needed for render
                             p_slice = np.zeros(chunk_len)
                        else:
                             chunk_len = 0 # Force wrap logic next time
                             valid_indices = valid_indices[:0]
                    else:
                        chunk_len = cut
                        valid_indices = valid_indices[:cut]
                        p_slice = p_slice[:cut]

            elif not forced_indices and p <= 0:
                overshoot = valid_indices < effective_start
                if np.any(overshoot):
                    cut = np.argmax(overshoot)
                    if cut == 0:
                        if self.scratch_mode:
                             chunk_len = frames - processed
                             valid_indices = np.full(chunk_len, effective_start)
                             p_slice = np.zeros(chunk_len)
                        else:
                             chunk_len = 0
                             valid_indices = valid_indices[:0]
                    else:
                        chunk_len = cut
                        valid_indices = valid_indices[:cut]
                        p_slice = p_slice[:cut]

            idx_int = valid_indices.astype(int)
             
            # ... interpolation logic needs to handle idx+1 for bounds
            # If p<0, idx can go down. S0 is correct.
            # Interpolation: s0*(1-alpha) + s1*alpha
            # If p<0, we are moving from idx down.
            # alpha is negative? No, alpha = val - int(val). Always [0, 1).
            # e.g. val=10.5. int=10. alpha=0.5.
            # val=10.4. int=10. alpha=0.4.
            # val=9.9. int=9. alpha=0.9.
            # Interpolation uses S0 and S1 (idx+1).
            # If val=9.9, we want between S9 and S10. Correct.
            
            # Boundary handling for S1 (idx+1)
            # If idx=len-1, idx+1 is out.
            
            # Bounds check clamp
            # If scratch mode, we clamped to limits.
            
            idx_int = np.clip(idx_int, 0, len(sample_data)-1)
            
            alpha = valid_indices - idx_int
            if sample_data.ndim > 1: alpha = alpha[:, np.newaxis]

            s0 = sample_data[idx_int]
            
            idx_next = idx_int + 1
            if self.looping:
                 mask_loop = idx_next >= self.loop_end
                 idx_next[mask_loop] = self.loop_start
            else:
                 idx_next = np.minimum(idx_next, len(sample_data)-1)
            
            s1 = sample_data[idx_next]
            
            chunk_out = s0 * (1.0 - alpha) + s1 * alpha
            
            # Crossfade Logic
            if self.looping and self.crossfade_frames > 0:
                 cf_start = self.loop_end - self.crossfade_frames
                 in_fade_mask = valid_indices >= cf_start
                 if np.any(in_fade_mask):
                     loop_len = self.loop_end - self.loop_start
                     fade_indices = valid_indices[in_fade_mask]
                     
                     fade_alpha = (fade_indices - cf_start) / self.crossfade_frames
                     fade_alpha = np.clip(fade_alpha, 0.0, 1.0)
                     if sample_data.ndim > 1: fade_alpha = fade_alpha[:, np.newaxis]
                     
                     wrap_indices = fade_indices - loop_len
                     w_idx_int = wrap_indices.astype(int)
                     w_alpha = wrap_indices - w_idx_int
                     if sample_data.ndim > 1: w_alpha = w_alpha[:, np.newaxis]
                     
                     ws0 = sample_data[np.clip(w_idx_int, 0, len(sample_data)-1)]
                     ws1 = sample_data[np.clip(w_idx_int+1, 0, len(sample_data)-1)]
                     w_sample = ws0 * (1.0 - w_alpha) + ws1 * w_alpha
                     
                     c_out = chunk_out[in_fade_mask]
                     mixed = c_out * (1.0 - fade_alpha) + w_sample * fade_alpha
                     chunk_out[in_fade_mask] = mixed

            # Mix accumulation
            if channels == 1 and out_buf.shape[1] > 1:
                out_buf[processed:processed+chunk_len] += chunk_out[:, np.newaxis]
            else:
                out_buf[processed:processed+chunk_len] += chunk_out
            
            # Update state
            processed += chunk_len
            if chunk_len > 0:
                 current_pos = valid_indices[-1] + p_slice[-1]
            else:
                 # Force wrap trigger if Stuck
                 # If scratch mode, we stay stuck (parked)
                 pass

            
        self.position = current_pos
        
        # Apply Volumes
        # gain_curve * env_curve
        total_gain = gain_curve * env_curve
        # out_buf is always (frames, channels), so a per-frame curve needs
        # its channel axis even when channels == 1 -- without it a mono
        # device broadcast (frames,) against (frames, 1) into (frames, frames).
        if total_gain.ndim == 1:
            total_gain = total_gain[:, np.newaxis]
            
        out_buf *= total_gain
        return out_buf


def output_devices():
    """(index, name, output channel count) for every device that can play.

    The list reflects what PortAudio saw at process start; a device plugged
    in later will not appear until the next launch, because rescanning means
    tearing PortAudio down while streams may be open.
    """
    found = []
    try:
        for index, info in enumerate(sd.query_devices()):
            if info.get('max_output_channels', 0) > 0:
                found.append((index, info['name'],
                              int(info['max_output_channels'])))
    except Exception as error:
        print(f"output_devices: {error}")
    return found


class SamplerEngine:
    # However many outputs an interface claims, opening more than this many
    # is beyond what anyone is patching to; it bounds the per-block buffer.
    MAX_CHANNELS = 32

    def __init__(self, sample_rate=44100, channels=2, device=None):
        self.sample_rate = sample_rate
        self.channels = channels
        # None means the system default output. Otherwise a PortAudio device
        # index or name, as sounddevice accepts either.
        self.device = device
        self.device_name = ''
        self.voices = [Voice(sample_rate=sample_rate) for _ in range(128)]
        self.stream = None
        self.active = True
        self.master_volume = 1.0
        self.output_level = 0.0
        # Compiled modular synth graph (see synth_core.py), or None. Assigned
        # from the main thread as a whole object so the audio thread always
        # sees a consistent program; it is read once per callback.
        self.program = None
        # Extra sources rendered straight into the mix -- streamed speech
        # from eleven_labs, for one. Each has render_into(mix, frames). The
        # list is replaced whole on every change, never mutated, so the
        # audio thread reads a consistent snapshot without a lock.
        self.renderers = []

    def start(self):
        try:
            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                device=self.device,
                callback=self._stream_callback(),
                blocksize=512
            )
            # The callback is Python, so it needs the GIL, and a thread that
            # takes the GIL from it keeps it for a whole switch interval. At
            # the default 5 ms, keystrokes in a placeholder (16 ms of fuzzy
            # matching) stretched callbacks to 11.6 ms; at 1 ms, to 7 ms.
            sys.setswitchinterval(0.001)
            audio_watchdog.start()
            self.stream.start()
        except (sd.PortAudioError, OSError) as e:
            print(f"SamplerEngine: failed to open audio output ({e})")
            self.stream = None
            self.active = False
            return False
        try:
            info = sd.query_devices(self.stream.device)
            self.device_name = info['name']
        except Exception:
            self.device_name = str(self.device) if self.device is not None else 'default'
        self.active = True
        return True

    def set_device(self, device=None, channels=None):
        """Reopen the output on another device, or the same one wider.

        Main thread only, and audibly not free: the stream closes and reopens,
        so there is a moment of silence. Voices, samples, the synth program
        and the master volume all survive -- only the stream is replaced.

        `channels` defaults to everything the device has, so a six-channel
        interface arrives with all six ready to be addressed rather than
        needing a second call once someone patches channel five.

        Returns (ok, message). On failure the previous device is reopened,
        so a typo costs an error message, not the audio.
        """
        # Remember the device actually playing, not None: None means "the
        # system default", which may by now be the very device that is about
        # to fail (macOS makes a new HDMI display the default), so falling
        # back to None would land on the broken device and leave no output.
        previous_device = self.device
        if self.stream is not None:
            try:
                previous_device = int(self.stream.device)
            except (TypeError, ValueError):
                pass
        previous = (previous_device, self.channels)
        try:
            info = sd.query_devices(device if device is not None
                                    else sd.default.device[1])
        except Exception as error:
            return False, f'no such device ({error})'
        available = int(info.get('max_output_channels', 0))
        if available < 1:
            return False, f"{info['name']} has no outputs"
        wanted = available if channels is None else int(channels)
        wanted = max(1, min(wanted, available, SamplerEngine.MAX_CHANNELS))

        # stop() mutes before closing so the stream does not click, and that
        # mute must not outlive the switch.
        volume = self.master_volume
        self.stop()
        self.device = device
        self.channels = wanted
        opened = self.start()
        if not opened:
            self.device, self.channels = previous
            self.start()
            self.master_volume = volume
            return False, f"could not open {info['name']}; previous device restored"
        self.master_volume = volume
        return True, f"{self.device_name}, {self.channels} channels"

    def stop(self):
        if self.stream:
            self.master_volume = 0.0
            sd.sleep(100)
            self.active = False
            try:
                self.stream.stop()
                self.stream.close()
            except (sd.PortAudioError, OSError) as e:
                print(f"SamplerEngine: error closing audio stream ({e})")
            self.stream = None

    def set_master_volume(self, vol):
        try:
            self.master_volume = max(0.0, float(vol))
        except (ValueError, TypeError):
            pass

    def claim_voice(self, voice_index, owner, routed=False):
        """Record which sampler node's tap a voice now belongs to.

        Main thread, before the trigger is queued. `owner` is the claiming
        node's VoiceTapUnit (or None for nodes without signal outlets), and
        `routed` whether that tap is patched, so the voice plays through the
        claimer's patch and not through whichever node last held it.
        """
        if 0 <= voice_index < 128:
            v = self.voices[voice_index]
            v.owner = owner
            v.routed = bool(routed)

    def play_voice(self, voice_index, sample, volume=None, pitch=None, mode='normal', start_pos=None):
        if 0 <= voice_index < 128:
            # We pass mode directly to trigger to ensure atomic reset
            self.voices[voice_index].trigger(sample, volume, pitch, mode=mode, start_pos=start_pos)

    def set_voice_pitch(self, voice_index, pitch):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_pitch(pitch)

    def set_voice_volume(self, voice_index, volume):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_volume(volume)

    def set_voice_loop_window(self, voice_index, loop, loop_start, loop_end, crossfade_frames):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_loop_window(loop, loop_start, loop_end, crossfade_frames)

    def set_voice_playback_range(self, voice_index, start, end):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_playback_range(start, end)

    def set_voice_envelope(self, voice_index, attack, decay, curve=1.0):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_envelope(attack, decay, curve)

    def set_voice_scratch_target(self, voice_index, pos):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_scratch_target(pos)

    def set_voice_scratch_params(self, voice_index, max_vel, accel):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_scratch_params(max_vel, accel)
            
    def set_voice_scratch_tuning(self, voice_index, threshold, exponent):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_scratch_tuning(threshold, exponent)

    def set_voice_mode(self, voice_index, mode):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_mode(mode)
            
    def set_voice_granular_params(self, voice_index, density, duration, jitter_pos, jitter_pitch, jitter_dur):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_granular_params(density, duration, jitter_pos, jitter_pitch, jitter_dur)

    def set_voice_grain_position(self, voice_index, pos):
        if 0 <= voice_index < 128:
            self.voices[voice_index].set_grain_position(pos)

    def add_renderer(self, renderer):
        if renderer not in self.renderers:
            self.renderers = self.renderers + [renderer]

    def remove_renderer(self, renderer):
        self.renderers = [r for r in self.renderers if r is not renderer]

    def stop_voice(self, voice_index):
        if 0 <= voice_index < 128:
            self.voices[voice_index].release()

    def stop_all(self):
        for v in self.voices:
            v.release()

    def _stream_callback(self):
        if not audio_watchdog.ENABLED:
            return self.audio_callback
        watched = audio_watchdog.wrap(self.audio_callback)
        watched.sample_rate = self.sample_rate
        return watched

    def audio_callback(self, outdata, frames, time, status):
        outdata.fill(0)
        mix = np.zeros((frames, self.channels), dtype=np.float32)

        # Voices are stereo instruments whatever the stream width: they render
        # at most two channels and land on the first two of the mix. The wider
        # channels belong to the synth graph, where audio_out~ addresses them
        # by number.
        voice_channels = min(2, self.channels)

        active_voices = 0
        for v in self.voices:
            # We process even if not 'active' to catch tail end of releases?
            # The process method checks active and returns zeros efficiently.
            # But we can optimize by checking a flag?
            # Voice.active is set/unset inside process() sometimes (end of decay).
            # But checking it here is RACY if we don't own it.
            # Voice state is owned by audio thread (us). So it is safe to read.

            # Optimization: Check if active before calling process (save function overhead)
            # BUT process() handles the command queue! We must call process() if there are pending commands!
            if v.routed:
                continue
            if v.active or not v._command_queue.empty():
                try:
                    voice_out = v.process(frames, voice_channels)
                except Exception as e:
                    # Never let a voice exception take down the audio thread.
                    # Disable the voice and surface the error once.
                    v.active = False
                    print(f"SamplerEngine: voice exception, disabling voice ({e})")
                    continue
                mix[:, :voice_channels] += voice_out
                active_voices += 1

        # Modular synth graph shares this stream so both worlds land on one
        # device. A failure here disables the graph rather than killing audio.
        program = self.program
        if program is not None:
            try:
                program.render(mix, frames)
            except Exception as e:
                self.program = None
                print(f"SamplerEngine: synth program exception, disabled ({e})")

        for renderer in self.renderers:
            try:
                renderer.render_into(mix, frames)
            except Exception as e:
                self.remove_renderer(renderer)
                print(f"SamplerEngine: renderer exception, removed ({e})")

        mix *= self.master_volume

        # Calculate Level (Peak)
        if mix.size > 0:
            self.output_level = np.max(np.abs(mix))
        else:
            self.output_level = 0.0

        np.clip(mix, -1.0, 1.0, out=mix)

        if not self.active: mix.fill(0)
        outdata[:] = mix
