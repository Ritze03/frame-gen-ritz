#pragma once

// pacing.h -- frame-generation PACING: which frame to show at which moment, and
// whether to generate at all. Host-agnostic: header-only C++17, no Vulkan, no OS
// calls, no clock of its own -- every time is passed in, as nanoseconds on any
// monotonic base. namespace framegen::pacing.
//
// The host (a compositor, a player, a test) feeds the Pacer three things --
// real-frame ARRIVALS (OnArrival), PAINTS (OnPaint, one per present tick, with the
// current Inputs) and, now and then, a STATUS request (TakeStatus) -- and applies
// the Decision each paint returns: which real frames / which t the renderer
// (framegen::Interpolator::recordSynth) is to generate, or that the real frame is
// to be shown as it is. The library's renderer needs none of it: this header only
// decides. INTEGRATION.md's "Pacing" section has the host contract and a minimal
// loop; gpu/pacingtest.cpp drives the whole thing with a fake clock.
//
// Vocabulary. A "present tick" is one display refresh: the moment the host can put
// a new image on screen (a vblank, a compositor frame callback, a timer standing
// in for either); its time, V, is when the image of THAT paint is shown. A
// "frame id" is any host-chosen identity of a real frame (a commit counter, a
// buffer sequence number): the same id means the same image, 0 means none.
//
// THREE FEATURES, ONE CONTENT TIMELINE. Frame generation, motion blur and the
// lag-spike buffer are separate switches that can all be on at once; each owns
// exactly one dimension of the same plan, so every combination falls out:
//   * the BUFFER   -- how far behind real time we show: the LAG-SPIKE BUFFER (below),
//                     plus the manual hook Inputs::extraDelayNs, both added to the base
//                     delay D (0 = none).
//   * FRAME GEN    -- which instants get an output frame (the cadence): fixed N,
//                     target fps, pause at refresh. Off (Inputs::frameGen false): one
//                     output per real frame, at that frame's own time plus D, and a gap
//                     the delay covers is filled by synths ("real-rate" planning).
//   * MOTION BLUR  -- what each output shows over time: a window [t0, t1] in the pair
//                     that brackets the output's content time (see BlurWindow).
// Every Decision carries {prevId, currId, t0, t1, showId, ...}: the host makes
// exactly ONE renderer call, recordSynthBlur( prev, curr, out, t0, t1 ), which is a
// plain synth when t0 == t1 and a real frame when it ends at 1. One estimate per
// real pair serves all of them; the cost guard budgets the estimate plus every
// synth of every blur sample; a reset resets all three; Report states each part
// separately. With frame generation off, no blur and no delay the pacer is a
// pass-through (Reason::Off, inert). Pause at refresh only concerns the cadence: a
// game that already reaches the output rate is planned real-rate when blur or the
// buffer is on (one blurred, delayed output per real frame), else passed through.
//
// THE MODEL: PER-TICK FRACTIONAL PACING.
// There is no "N" inside the pacer. Every output frame -- every present tick that
// the output cadence says should get a new image -- is generated for its OWN
// moment between two real frames:
//
//   * a real frame carries its arrival time (the earliest instant it could have
//     been shown: the game's frame fence signalling, see OnArrival); the frames
//     in play are A0 (before) and A1;
//   * an output frame painted for the present tick at time V shows CONTENT TIME
//         tau = V - D          (D = the delay, per priority, see below)
//     which lies between two real frames: t = (tau - A0) / (A1 - A0);
//   * t >= 1 (tau has caught up with the newest real frame): show that real
//     frame itself, no synth. Otherwise a synth at t.
//
// So "how many generated frames per real frame" is never chosen or held: it
// falls out of t from the latest arrivals, on the very next pair. A fixed
// multiplier N only sets the OUTPUT INTERVAL o = max(interval / N, 1/refresh)
// -- more frames than the display can show simply saturate at the refresh
// rate, nothing steps down. Target fps mode sets o = 1 / min(target, refresh).
// When o is longer than one tick only the ticks where a phase accumulator crosses
// o get a new image (Bresenham), so the average output rate is exact.
//
// DELAY D, per Priority (the user's "one for low latency and one for maximum
// smoothness"):
//   Low latency : D = max(0, i - o) + margin, i the smoothed interval, o the output
//     interval; margin = the 75th percentile of the arrival jitter, at most 1 ms and
//     20% of i (0 for a steady game). At a fixed N this is (N-1)/N of a game interval.
//     The latest interval replaces the smoothed one only when it is genuinely early
//     or late (more than max(2 ms, 15%) off): such a frame SNAPS the content time to
//     the new pair (latency-first rule), so uneven motion on really jittery frame
//     times is accepted. Minimal delay is the point: there is no floor of one o and
//     no allowance for the paint's lead, so a frame landing a little late may leave
//     one tick repeating its output (a few % of the ticks at +-1 ms jitter). Why not
//     the worst-case jitter + the lead + a floor (gamescope-ritz 8e806c4): they kept
//     every tick filled but put D at 8 ms at 120-210 fps on 280 Hz, no lower than
//     Smoothness -- "I feel like the input latency has become worse".
//   Smoothness  : D = median interval + margin (margin = max(2 ms, the spread
//     of recent intervals), capped at half an interval). tau advances evenly at
//     the output rate; the pair being played may be one OLDER than the newest
//     (so frames are queued by about one game interval). A late real frame
//     holds at t = 1 instead of hitching; an early one is absorbed by the
//     margin. Costs about one game frame of delay.
//   Why the pair can be older only in Smoothness: with D >= one interval the
//   newest real frame has usually ARRIVED while tau is still inside the pair
//   before it. The host's renderer therefore keeps the last kHistory (3) real
//   frames.
//
// tau is MONOTONIC: an output frame never shows content older than the one
// before it (tau >= tau_last), however D moves.
//
// PASS-THROUGH (the real frame, shown at once, renderer inert) only when:
//   - the game's rate already reaches the output rate (interval <= o, with a
//     ratio band for hysteresis: stop generating below 1.005, start again above
//     1.04, and a change must also hold for a dwell: see "THE GENERATE / PASS DECISION");
//   - the renderer is unavailable (Inputs::rendererOk false -- it is still
//     driven, so it re-checks);
//   - the cost guard trips (below).
// VRR / tearing are NOT a pass-through reason: while generating, the host paces
// its own output frames on the tick timer exactly as on a fixed-refresh display
// (PaintTick() below is the one rule a host loop can use), and while passing
// through it behaves as it always did.
//
// COST GUARD ("Limit to GPU speed"). The renderer reports the estimate's and one
// synth's GPU time. Generation per game interval is estimate + the synths:
// when that would exceed 25% of the interval, the output rate is LOWERED
// (o raised) until it fits; if not even one generated frame per pair fits it
// passes through. A probe retries every 10 s. No timestamps, no guard.
// Inputs::costGuard false turns all of it off (costs are still read).
//
// LATENCY. A newer real frame is seen by the very next paint: nothing is ever
// queued except by Smoothness's deliberate delay.
//
// "The present tick" enters through Inputs::presentNs only, so a timer that is not
// the display's own can feed its own present time with no other change:
// tau = V - D is exactly as valid for it (see the next section).
//
// BEYOND THE REFRESH RATE (Inputs::pauseAtRefresh false). With pauseAtRefresh true
// (default) all of the above holds: the output is capped at the refresh and
// generation stops once the game alone reaches it. With it false the refresh cap
// is GONE:
//   * Fixed N : o = interval / N, no 1/refresh floor -- N-1 frames per real pair
//     however fast the game is (200 fps at 4x = 800 output frames a second);
//   * Target  : the target is not clamped to the refresh;
//   * pass-through only when the game itself reaches the output rate (never for
//     Fixed, since N >= 2; game fps >= target for Target), the renderer is
//     unavailable, or the cost guard trips -- the cost guard is what then bounds
//     the output.
// An output interval shorter than a tick cannot be driven by the display's tick,
// so the pacer asks for ExtraTimer(): the host arms a timer for each output
// frame's own time and paints on it (V = that time). That only makes sense where
// a present between ticks is shown or discarded without blocking -- a nested
// Wayland window (the host shows the newest buffer), or a tearing flip. Where it
// is not, the host says so with Inputs::canExceedRefresh false (a plain
// display without tearing, an offscreen sink, VR) and "off" then behaves
// exactly as "on": capped at the refresh, tick-paced. canExceedRefresh is a
// host-provided capability: the pacer cannot know what the display path allows.
//
// THE LAG-SPIKE BUFFER (Inputs::lagBuffer; off by default, then byte-identical).
// Some games hitch: a frame arrives one, two, three intervals late. The buffer keeps
// a small adaptive extra delay D_buf, so that when the next hitch comes the content
// time is still inside the pair that ends at the late frame and the gap is filled with
// generated frames instead of frozen. It is independent of the multiplier and of
// blur; it adds to D and to nothing else.
//   * DETECTION (OnArrival): an interval above kLagSpikeRatio (1.3; 1.75 until 2026-10-05) x
//     the smoothed interval AND at least kLagSpikeMinMs (2 ms) longer is a spike of size
//     interval - smoothed  ms ("missing frames x interval"). Kept in a ring of kLagSpikeMax
//     (time, size). Why 1.3: the user wanted a hiccup shorter than a missing frame (14 ms at
//     10 ms, 1.4x) to count and be bridged next time; ordinary jitter (60 fps +-4 ms peaks at
//     1.24x) stays under it, and the 2 ms floor keeps a fast game's noise (a 240 fps game's
//     4.2 ms interval x 1.3 is 1.2 ms) from being a spike. No jitter floor beyond that.
//   * JUDGEMENT: a spike larger than maxBufferMs is an OUTLIER (a shader compile, a
//     disk hitch: 10 fps): never sized for, only counted (Report::outliersIgnored).
//   * RECENCY: weight w(age) = 0.3 + 0.7 x (1 + cos(pi x age / lookback)) / 2 for
//     age <= lookback (1 when new, 0.3 at the end, smooth), 0 beyond. Base = max over
//     spikes of size x w: the newest big one dominates, older ones fade but are never
//     dropped inside the window, so a game that hitches every few minutes keeps a
//     steady buffer. While spikes recur (>= 1 in the window, >= 2 seen this session)
//     the base is at least kLagFloorFrac (0.5) x the session's EWMA of spike sizes
//     (alpha 0.15), so history is not thrown away. Target = base x 1.10 + 1 ms, clamped
//     to [0, maxBufferMs] (and to what kHistoryMax frames can hold at this game rate).
//   * STALL CREDIT (2026-10-05): a spike larger than the delay applied (m_flDelayMs, the
//     total D of the last paint; 0 when passing through) and within maxBufferMs grows D_buf
//     AT ONCE by the difference (NoteSpike notes it, UpdateBuffer spends it, never past the
//     target and so never past the history cap, ForceMax, or the instant-off). Why: the
//     display already stood still for the stall, so the content time may resume from where
//     it stopped (tau = V - D_new lands on the held instant; the existing tau monotonic
//     clamp keeps it from going back) instead of freezing again on the next spike. Measured
//     with the ramp alone (100 fps, max 50, 60 ms stalls at 3, 3.5, 4, 5 s from nothing):
//     freezes of 58, 42, 29 and 0 ms -- "it waits"; with the credit 58, 0, 0, 0. The user:
//     "it should still detect lags and based on that determine the buffer size, but
//     otherwise it should make sure that for example we have a buffer of 50 and usually we
//     get a frame every 10 milliseconds, but then there isn't a frame for 14 milliseconds,
//     then it should just generate the frames for that as soon as it can based on the next
//     frame, if the lag spike was bigger than the buffer, then it obviously can't do that.
//     But then it should increase the buffer and then it should start working again", and
//     "We need to keep ignoring everything above max, since thats what max is for."
//   * RAMP: D_buf otherwise never jumps. It moves toward the target by at most kLagRampEps (3 %)
//     of real time, i.e. content time plays at 0.97x while it grows and 1.03x while it
//     shrinks (tau stays monotonic): the margin above the credited size, a raised max, the
//     test modes and all shrinking. Shrinking starts only after the target has been
//     more than 3 ms below D_buf for 2 s (the look-back decay, not a flicker).
//     EXCEPTION: switching the buffer OFF (LagBufferSettings::enabled false) drops it to 0
//     on the very next paint: one forward step of tau, which stays monotonic.
//   * TEST MODE: ForceMin pins the target at 0, ForceMax at maxBufferMs (through the same
//     ramp, no band, no wait).
//   * HISTORY: HistoryDepth() = ceil((base delay + max(D_buf, target) + manual delay) /
//     interval) + 2, 3 with no delay: it grows AHEAD of the ramp and shrinks only
//     after a 2 s dwell and only past frames the content time has left.
// The buffer works because D >= spike: the late frame has arrived by the time the
// content time needs the gap filled. The first hitch of a session always freezes, and so does
// one larger than the delay then applied -- once: it grows the delay to its size on the spot.

// THE GENERATE / PASS DECISION (Pacer::Evaluate; 2026-10-05, from a user report).
// Whether the pacer generates or passes the game's frames through is decided on the ratio
// r = game interval / output interval: generating stops once r < kStopRatio (1.005, the game
// reaches the output rate) and starts again once r > kStartRatio (1.04; it was 1.02 / 1.10
// until 2026-10-06, see "THE BAND" below). THE REPORT: the HUD
// in "Both" mode kept switching between "game > output" and the lone game number "for no
// apparent reason". THE MEASUREMENT: a 4-minute CS2 session at 280 Hz (Target = display
// refresh, Smoothness, Pause at refresh off) logged 246 alternating "generating" / "passing
// through" lines in 246 s (median 1.0 s apart, every pass-through "GameTooFast"), the game's
// measured rate wandering 210..330 fps around the 280 Hz target. THE CAUSE: r was taken from
// the SAME interval the pacing uses, the median of the last kIntervalWindow (8) arrival
// intervals: about 30 ms of history at 270 fps, which ordinary frame-time jitter swings by
// +-50 fps, so the 20 fps band (254.5 .. 274.5 fps at 280 Hz) was crossed constantly. A
// simulation driving this header (280 Hz, Target auto, 262 fps game, 10% jitter) generated
// 62% of the time with 660 flips a minute; a 25% jitter 1300; the same with an explicit
// target of 400 at 380 fps (900); a Fixed 3x with Pause at refresh on at 270 fps (500).
// THE FIX, two parts that act only on the DECISION (the 8-sample median still drives the
// pacing, tau, the margin, the cost guard and the blur: the output is as responsive as ever):
//   1. The ratio is judged on a STEADY rate (SteadyRate): a frame-weighted exponential mean of
//      the intervals, time constant kSteadyTauMs (300 ms), each interval clamped to
//      [mean / 2, 2 x mean] first (one 50 ms hitch among 3.7 ms frames moves it ~1%). The
//      band was kept at first (1.02 / 1.10): with 0.8% noise (10% jitter) instead of 15% it
//      was wider than the noise, so it neither needed widening nor flapped. It was TOO wide,
//      see "THE BAND" below.
//   2. A change of state must HOLD: the opposite condition continuously true for
//      kStopDwellMs (1000) to stop, kStartDwellMs (300) to start; leaving the condition
//      restarts the clock. Stopping late costs almost nothing (a generated frame the game
//      did not need); starting late costs smoothness, so it is the quicker of the two.
//   The first decision after a start or a change of settings uses the stop ratio alone, with
//   no dwell, as before. Video (OnFrame) keeps its exact PTS interval and no dwell.
// MEASURED, same simulation (mean of 10 seeds, 60 s each, flips per minute before -> after):
// 262 fps j10% 649 -> 0; 270 j10% 483 -> 0; 270 j25% 1254 -> 0; 270 with a +-15% slow drift
// 108 -> 1.5 (the drift genuinely crosses the band twice a period); Target 400 at 380 fps
// 864 -> 0; Fixed 3x Pause on at 270 fps 483 -> 0; a game wandering 210..330 fps with 1..3 s
// periods 137 -> 37 (a swing that fast and that wide is real, not noise; the dwell bounds it
// at one change per 1.3 s, and it only changes when sustained). A game that really drops
// 300 -> 150 fps starts generating 0.42 s later; one that really rises 150 -> 320 stops 1.40 s
// later; a 50 ms or 90 ms hitch changes nothing (a stall of kGapResetNs or more is the gap
// path, as before).
// THE BAND (2026-10-06, from a second user report). THE REPORT, a CS2 player at 280 Hz, Target
// auto: "the adaptive mode sometimes for some reason doesn't boost up to the target FPS, and
// I don't get why, especially because [CS2] doesn't use any GPU basically". THE CAUSE, two
// parts, both of them "stuck passed through while 2..9% under the target":
//   1. The band above was sized for the old 8-sample median's 15% noise and kept after the steady
//      rate cut the noise to 0.8% (2% at 25% jitter). A game that had passed through (above the
//      target for a moment, or after a hitch) only started generating again once its steady rate
//      fell below target / 1.10 = 254.5 fps, so a game wandering 255..274 fps stayed passed
//      through at 255..274 fps on screen: no boost, with the GPU idle. A step 300 -> 260 fps
//      never started at all.
//   2. The FIRST decision (stop ratio alone, no dwell) was taken as soon as the estimate was
//      valid, on the median of 4..8 intervals (about 6% noise). A 262 fps game whose young
//      estimate read "reaches the target" (ratio <= 1.02) was passed through, and the band
//      then held it there for the whole session: 76 of 300 simulated sessions at 10% jitter
//      (79 at 25%) started stranded that way. That is the "sometimes".
// THE FIX, three changes, the dwells unchanged:
//   * kStartRatio 1.10 -> 1.04: start when the steady game rate is 4% below the target
//     (269 fps at 280).
//   * kStopRatio 1.02 -> 1.005: stop when the game reaches the target, not 2% before it. Why it
//     moved too: with the stop at 1.02 every start <= 1.04 flapped (275 fps j25%: 3.5-4.5 flips
//     a minute, up to 8, against the <= 3 the tests hold) because the band was only 1-2% wide
//     against the 2% noise, and a start of 1.05 left a 272 fps game stranded (33% generating).
//     With the stop at 1.005 a game at 275..278 fps keeps generating the missing 2..5 fps:
//     the output reaches 280 where a pass-through at 275 fps j10% presents only 267 (a vblank
//     latch drops frames that a generated one fills). Why 1.005 and not 1.0: video (OnFrame)
//     and any exactly periodic game at the output rate have ratio 1.0 +- rounding, which must
//     read "reaches it", not "just under"; 0.5% is also under the steady rate's own noise.
//   * The first decision is re-taken at every paint (still on the stop ratio alone, no dwell)
//     until the steady rate is mature (SteadyRate::Mature: past the seeding median and one
//     kSteadyTauMs of frames, about 0.3 s), and only then committed to the band and the dwell.
//     Why not just wait (Warming): nothing is lost by generating from the first valid estimate,
//     and a config change (which also re-takes the first decision) has a mature estimate at once.
// A generated frame at 1.01x is a real one in ~100 outputs: that is the point (output AT the
// target); the game's own frames are shown as they are and the extra ones sit between them.
// The band's limit: a steady rate inside it (269..278.6 fps at 280 Hz) keeps whichever state it
// is in, so a game that falls from above the target to 272 fps stays passed through until
// it drops below 269; a narrower band flaps (see above).
// MEASURED (mean of 10 seeds, 60 s, 280 Hz Target auto, generating share / flips a minute /
// presented fps), before (1.02 / 1.10, first decision on the young estimate) -> after:
//   262 j10% 80% 0.0 276 -> 100% 0.0 280;   268 j10% 60% 0.0 273 -> 100% 0.0 280;
//   272 j10% 30% 0.0 269 -> 100% 0.0 280;   275 j10% 5% 0.3 267 -> 100% 0.0 280;
//   278 j10% 1% 0.0 268 -> 47% 0.6 273;     282 j10% 0% 270 -> 0% 270;  290 j10% 0% 273 -> 0% 273;
//   268 j25% 30% 0.0 256 -> 100% 0.0 280;   272 j25% 27% 0.1 256 -> 100% 0.0 280;
//   275 j25% 12% 0.3 253 -> 91% 0.4 277;    278 j25% 3% 0.3 252 -> 56% 1.2 267;
//   290 j25% 0% 257 -> 0% 257 (passed through, as before);
//   +-15% drift at 270 46% 1.5 276 -> 56% 2.0 278; Pause at refresh on, 270 j10%: 50% 272 -> 100% 280;
//   Target 400 at 380 fps j10% 70% 280 -> 100% 280; wander 210..330 fps (1-3 s) 66% 37 268 -> 75% 35 272.
//   A step 300 -> 260 fps never started -> starts after 0.75 s (the 0.3 s dwell plus the steady
//   rate crossing 269); 300 -> 150 0.42 s -> 0.38 s; 260 -> 300 stops after 0.92 s -> 1.19 s;
//   a 50 / 90 ms hitch still changes nothing.
// THE STEADY "GENERATING" SIGNAL (Report::generating, steadyMultiplier): fgActive / activeN
// report the INSTANTANEOUS state. generating = the pacer is in the Generate state AND a generated
// frame (t < 1 from a pair) was presented within the last ~1 s: NO multiplier gate (2026-10-05).
// Why: it first demanded an effective multiplier of >= 1.2x to turn on (>= 1.1x to stay), and
// when the output was paint-limited (target 335, game ~177 fps, ~1.28x) the multiplier hovered
// at the gate so a HUD's "game > output" separator flipped to the lone number while frame
// generation was generating all along. The user: "If its generating any frames, it should show
// the '>'. Otherwise that differentiation is useless." steadyMultiplier stays, informational
// only (the real ratio, for a line like "1.28x"). A genuinely ~1x pass-through is not
// Generate (the decision's own band, see THE GENERATE / PASS DECISION), so it reads false.
// MEASURED (paint-limited extra-timer host, target 335, 177 fps game, steady multiplier 1.18 /
// 1.13 / 1.09 / 1.05 / 1.01): the old signal read "generating" 40% / 0% / 0% / 0% / 0% of
// the status samples while frames were being generated all along; the new one 100%.

// VIDEO / TIMESTAMPS MODE (Pacer::OnFrame; the default stays arrival-timed, byte-identical).
// A video's frames carry presentation timestamps (PTS) and the decoder has the next ones
// ready, so nothing needs to be guessed from arrival times and no latency is at stake. The
// host announces each frame with OnFrame( id, ptsNs, ... ) instead of OnArrival and gives
// the media clock in Inputs (mediaOffsetNs, playbackRate): the present time at which PTS p
// is to appear is  V = mediaOffsetNs + p / playbackRate. The paint at V then shows the
// content time  tau = (V - mediaOffsetNs) * playbackRate  -- the PTS that belongs to V, D = 0
// -- exactly: t = (tau - pts_k) / (pts_k+1 - pts_k) with no clamp, so 24 fps film on a
// 144 Hz display lands every output at its own content time (no 3:2-style judder). Frame
// generation's cadence (fixed N, target fps, pause at refresh), blur and the cost guard work
// as before; the lag-spike buffer, extraDelayNs and the delay priorities are inert (there are
// no arrival spikes to size a buffer for and D is 0). If the next frame is not there yet
// (a decoder hiccup) the last real frame is held at t = 1 -- never extrapolated -- and
// Report::reason is WaitingForDecoder. In this mode the pacer is never inert: even a
// pass-through must schedule (frames are announced AHEAD, so "the newest" is not what is
// due). Pause / seek: Discontinuity() (or Reset()). INTEGRATION.md has the host contract.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <climits>
#include <cstdlib>

namespace framegen::pacing
{
	using Ns = uint64_t;

	constexpr Ns kNsPerMs = 1'000'000ull;

	// The game's frame interval = median of the last kIntervalWindow arrival
	// intervals, clamped to [1, 50] ms (1000 .. 20 fps).
	constexpr int    kIntervalWindow  = 8;
	constexpr int    kMinSamples      = 4;      // intervals needed before the estimate is trusted
	constexpr double kMinIntervalMs   = 1.0;
	constexpr double kMaxIntervalMs   = 50.0;
	// A gap longer than this between real frames drops the previous frame.
	constexpr Ns     kGapResetNs      = 100 * kNsPerMs;
	// Generation stops when game interval / output interval falls below
	// kStopRatio (the game reaches the output rate) and starts again once it is
	// back above kStartRatio: at 280 Hz it stops at 278.6 fps and starts below 269.2 fps.
	// Why this narrow (2026-10-06): the old 1.02 / 1.10 left a game 2..9% under the
	// target passed through once it had been there ("the adaptive mode doesn't boost up
	// to the target FPS", a CS2 at 255..274 fps with the GPU idle); the steady rate's
	// noise (0.8% at 10% jitter, 2% at 25%) no longer needs a band that wide. See
	// "THE BAND" in the header comment.
	constexpr double kStopRatio       = 1.005;
	constexpr double kStartRatio      = 1.04;
	// ... but that ratio is judged on the STEADY RATE (SteadyRate below), not on the 8-sample
	// median the pacing itself uses, and a change of state must also HOLD for a dwell. Why: a
	// game hovering near the output rate (a 210..330 fps CS2 at a 280 Hz target) swings its
	// 8-frame median (about 30 ms of history) by +-50 fps with ordinary frame-time jitter, which
	// crossed the 20 fps band once a second: the user's journal for a 4-minute session has 246
	// "generating" / "passing through" lines in 246 s (median 1.0 s apart, every pass-through
	// GameTooFast), and the HUD's "Both" readout flipped between "game > output" and the lone
	// game number "for no apparent reason". See "THE GENERATE / PASS DECISION".
	// Dwell to STOP generating is longer than to START: starting late costs smoothness (a
	// slow game shown unsmoothed), stopping late costs almost nothing (a generated frame in
	// a game that no longer needs it).
	constexpr double kStopDwellMs     = 1000.0;
	constexpr double kStartDwellMs    = 300.0;
	// A game that FELL far below the output rate re-starts generating without that dwell, and
	// the steady rate re-seeds from the 8-sample median once that median is more than
	// kStepRatio x the steady interval (a real step, not a hitch: a median shrugs off up to 3
	// of 8 samples). Why: the steady rate moves at most ~m^2 / kSteadyTau per frame (each
	// interval is clamped to 2x the mean), so a game falling 400 -> 60 fps took ~1.3 s to cross
	// the start band (+ the 0.3 s dwell) with generation off the whole time; a fixed multiplier
	// has no such decision. Inside the band (ratio < kDecisiveStartRatio) nothing changes.
	constexpr double kStepRatio           = 1.5;
	constexpr double kDecisiveStartRatio  = 1.5;
	// The steady rate's time constant, and how far one interval may stray from the running
	// value before it is clamped (a hitch counts as two frame times, not as 50 ms).
	constexpr double kSteadyTauMs     = 300.0;
	constexpr double kSteadyClamp     = 2.0;
	// ExtraTimer() band, as a ratio o / tick of the output interval o to the display tick:
	// paint on its own timer once o is more than 2% SHORTER than a tick (o < 0.98 tick,
	// the same 2% the cadence in PaintGenerated() uses), and go back to the tick timer
	// once o is no longer clearly shorter, o >= 0.995 tick. Between the two the previous
	// state holds, so an o hovering a hair under a tick does not flap. Both thresholds sit
	// BELOW o == tick: equality, which is exactly what Target "display refresh" yields,
	// must mean "not extra".
	// Why: the leave threshold used to be 1.02 (above o == tick), so once the timer had
	// been entered, e.g. by sweeping the Target slider above the refresh, `o < 1.02 tick`
	// stayed true at o == tick and it never left: a user's journal showed
	// "target display refresh ... (output timer)" for minutes in a Forza session.
	constexpr double kExtraEnter      = 0.98;
	constexpr double kExtraLeave      = 0.995;
	// No output interval is shorter than this (2000 fps): a fixed 2x of a 1000 fps game, or any 4x+ of a 500+ fps one.
	constexpr double kMinOutputMs     = 0.5;
	// Generation (estimate + synths) may use at most this share of a game
	// interval.
	constexpr double kCostBudget      = 0.25;
	// After a cost-guard pass-through nothing is generated, hence nothing is
	// measured; retry this often (one generated frame per pair) to see whether
	// the load has gone, and give up on a probe that measured nothing after
	// kCostProbeMaxNs.
	constexpr Ns     kCostProbeNs     = 10'000'000'000ull;
	constexpr Ns     kCostProbeMaxNs  = 3'000'000'000ull;
	// Video mode: frames announced ahead of the one being shown that the pacer holds
	// (OnFrame returns false when full), and the t within which a synth snaps to a real frame.
	constexpr int    kVideoLookahead  = 8;
	constexpr double kPtsSnap         = 1e-4;
	// Status is worth publishing this often.
	constexpr Ns     kStatusPeriodNs  = 250 * kNsPerMs;
	// Report::generating (the steady "frame generation is visibly working" signal): the plan is
	// Generate and a generated frame was presented within kGeneratingRecentNs (no multiplier gate).
	// Report::steadyMultiplier (informational) is taken over the last kGeneratingWindowNs of status
	// windows.
	constexpr Ns     kGeneratingRecentNs = 1000 * kNsPerMs;
	constexpr Ns     kGeneratingWindowNs = 1000 * kNsPerMs;
	constexpr int    kStatusWindows      = 8;

	// THE MOUSE TURN (Inputs::mouseTurn, see MouseTurn). The event store: a ring of running sums,
	// events less than kMouseMergeNs after an entry's first share it (it takes the last one's time),
	// an entry's motion happened at most kMouseSpreadNs before it.
	constexpr int     kMouseRing      = 1024;
	constexpr int64_t kMouseMergeNs   = 500'000;
	constexpr int64_t kMouseSpreadNs  = 8 * int64_t( kNsPerMs );
	// The calibration: consecutive pairs summed to blocks of at least kMouseBlockNs; what is learned
	// from is the change of speed from one block to the next, with a noise floor of kMouseNoise x
	// the picture width and a memory of kMouseMemory units of information. The
	// kMouseLags candidate lags lie kMouseLagsPer to a frame interval of the game, but at least
	// kMouseLagMinNs apart (first guess: index kMouseLagStart), because the lag goes with the
	// frame time: in Counter-Strike 2 it was 26 / 18 / 10 ms at 40 / 60 / 100 fps, and as a
	// number of ms it was wrong for seconds after every change of the frame rate.
	constexpr int64_t kMouseBlockNs   = 40 * int64_t( kNsPerMs );
	constexpr int     kMouseLags      = 41;
	constexpr int     kMouseLagsPer   = 8;
	constexpr int64_t kMouseLagMinNs  = 1'250'000;
	constexpr int     kMouseLagStart  = 8;
	constexpr double  kMouseNoise     = 0.02;
	constexpr double  kMouseMemory    = 8.0;
	constexpr double  kMouseLagSwitch = 0.9;    // a new lag's mismatch must be below this share of the current one's
	constexpr double  kMouseReadyInfo = 2.5;
	constexpr double  kMouseRival     = 4.0;    // another lag is ruled out when its mismatch (+ kMouseRivalFit) is
	constexpr double  kMouseRivalFit  = 0.02;   // exp( kMouseRival / information ) times the best one's (+ the same)
	constexpr double  kMouseRivalGain = 1.3;    // one that is not must give the same factor within this, less than a frame interval away
	constexpr double  kMouseReady     = 0.8;    // match (r squared) to go into use,
	constexpr double  kMouseAgain     = 0.85;   // and to replace a factor that was in use
	constexpr double  kMouseLost      = 0.5;    // below this the estimate starts afresh
	constexpr double  kMouseInverted  = 0.3;    // the vertical axis is inverted below -this x its own energy,
	constexpr double  kMouseInvertMin = 0.5;    // once that energy is this much
	// Does the picture follow the mouse? A running sum of log-likelihood ratios, one per block
	// (at most kMouseFollowStep either way), kept between 0 (no) and kMouseFollow (yes); the
	// answer changes only when it reaches the other end. Noise floor: kMouseFollowNoise x width.
	constexpr double  kMouseFollow      = 3.0;
	constexpr double  kMouseFollowStep  = 2.0;
	constexpr double  kMouseFollowNoise = 0.01;
	// The quick gate (a menu): consecutive pairs are summed until they should have moved more than
	// kMouseGatePx x width; less than kMouseGateShare of that measured (and less than
	// kMouseGateStill x width: an absurd factor must not keep it shut), twice in a row, shuts it.
	// (Summed, because one pair of a fast game never moves that far.)
	constexpr double  kMouseGatePx    = 0.005;
	constexpr double  kMouseGateShare = 0.05;
	constexpr double  kMouseGateStill = 0.001;  // ... and less than this x width
	constexpr double  kMouseMaxGain   = 0.005;  // more px per count than this x width is a chance match
	constexpr double  kMouseRampUpMs  = 150.0;
	constexpr double  kMouseRampDownMs = 100.0;
	// The time the counts are taken up to: at least `lead` before V, a slowly falling maximum of
	// V - now + kMouseLeadNs (so that the report after it is already known).
	constexpr double  kMouseLeadNs    = 1e6;
	constexpr double  kMouseLeadFall  = 0.01;   // per paint
	constexpr int64_t kMousePauseNs   = 250 * int64_t( kNsPerMs );   // no paint for this long: start afresh
	constexpr int64_t kMouseStaleNs   = 500 * int64_t( kNsPerMs );   // no real frame for this long: no turn
	constexpr int     kMouseArrivals  = 16;     // real frames a late camera fit may name
	constexpr float   kMouseShowPx    = 0.25f;  // a smaller turn leaves the real frame as it is
	constexpr float   kMouseSamePx    = 0.05f;  // a smaller change of the turn is the same picture

	// The largest fixed multiplier a host should offer (Inputs::multiplier is 2..kMaxN).
	constexpr int    kMaxN            = 8;
	// Smoothness: margin = max(kMinMarginMs, spread), at most half an interval.
	constexpr double kMinMarginMs     = 2.0;
	// Low latency: margin = the P75 arrival jitter, at most 1 ms and at most 20% of an interval.
	constexpr double kLowLatencyMarginMaxMs = 1.0;
	constexpr double kLowLatencyMarginFrac  = 0.2;
	// Generated frames per real pair, well under the library's 32-set ring.
	constexpr int    kMaxSynthsPerPair = 24;
	// A synth is never made closer than this to either real frame; a newest-pair
	// t above kRealSnapT shows the real frame itself.
	constexpr double kTMin            = 0.02;
	constexpr double kRealSnapT       = 0.98;
	// Real frames kept for pair selection (the renderer's ring is the same size).
	constexpr int    kHistory         = 3;
	// With a delay (the lag-spike buffer, Inputs::extraDelayNs) the number of real frames kept
	// FOLLOWS the delay: ceil((base delay + buffer) / game interval) + kHistoryMargin
	// (HistoryDepth(), Report::historyFrames), never fewer than kHistory, never more than
	// kHistoryMax. The ceiling is NOT derived from kMinIntervalMs: 65 covers the largest buffer
	// (kLagMaxBufferMs, 250 ms) up to 250 fps (ceil(250/4) + 2); above that the buffer's cap
	// (LagTargetMs: (kHistoryMax - kHistory - kHistoryMargin) x interval) shrinks with the
	// interval instead (150 ms at 400 fps, 60 ms at 1000 fps), because each frame
	// the host keeps costs it one frame of memory (see INTEGRATION.md).
	constexpr int    kHistoryMargin   = 2;
	constexpr int    kHistoryMax      = 65;
	// Depth shrinks only after the wanted depth has stayed lower for this long (no allocating
	// back and forth), and only once the content time has moved past the frames to drop.
	constexpr double kDepthShrinkDwellMs = 2000.0;

	// ---- the lag-spike buffer's constants (see LagBufferSettings and "LAG-SPIKE BUFFER") ----
	constexpr double kLagSpikeRatio    = 1.3;     // an interval above this x the smoothed one is a spike (1.75 until 2026-10-05) ...
	constexpr double kLagSpikeMinMs    = 2.0;     // ... and at least this many ms longer than it (a 240 fps game's 4.2 ms x 1.3 is 1.2 ms of noise)
	constexpr int    kLagSpikeMax      = 64;      // spikes remembered (the lowest-weighted is replaced when full)
	constexpr double kLagWeightMin     = 0.3;     // a spike's weight at the end of the look-back window (1 when new, 0 beyond)
	constexpr double kLagMarginFrac    = 0.10;    // target = size x (1 + this) + kLagMarginMs
	constexpr double kLagMarginMs      = 1.0;
	constexpr double kLagFloorFrac     = 0.5;     // while spikes recur: the buffer is at least this x the long-run mean size
	constexpr double kLagEwmaAlpha     = 0.15;    // the long-run mean's weight of a new spike
	constexpr double kLagRampEps       = 0.03;    // the buffer changes by at most this per unit of real time (content speed 1 +- 3 %)
	constexpr double kLagRampMaxDtMs   = 100.0;   // one paint never moves the buffer by more than this x kLagRampEps
	constexpr double kLagShrinkBandMs  = 3.0;     // the buffer shrinks only once it is this far above its target ...
	constexpr double kLagShrinkDwellMs = 2000.0;  // ... for this long
	constexpr double kLagMaxBufferMs   = 250.0;   // LagBufferSettings::maxBufferMs's upper bound
	constexpr double kLagMaxLookbackSec = 600.0;  // ... and lookbackSec's (1 .. this)

	// The lag-spike buffer's test mode: pin the target instead of following the spikes (the
	// buffer still gets there through the same ramp), so a user can feel each end.
	enum class LagTestMode : uint8_t { Off, ForceMin, ForceMax };

	// The lag-spike buffer's settings. Off by default: the pacer is then byte-identical to one
	// without the buffer. Read fresh at every paint; every field is clamped to its range.
	struct LagBufferSettings
	{
		bool   enabled = false;
		double lookbackSec = 300.0;    // 1 .. kLagMaxLookbackSec: how far back spikes count
		double maxBufferMs = 50.0;     // 0 .. kLagMaxBufferMs: the buffer's cap; a spike larger than this is an outlier
		LagTestMode testMode = LagTestMode::Off;   // ForceMin: target 0; ForceMax: target maxBufferMs (needs enabled)
	};

	enum class Mode : uint8_t { Off, Fixed, Target };
	enum class Priority : uint8_t { LowLatency, Smoothness };

	// Why the output is (or is not) a generated frame; status only (Report::reason).
	// A host that has its own enum of the same list can static_assert the values.
	enum class Reason : uint8_t
	{
		Normal,
		Off,
		WarmingUp,
		CostGuard,
		GameTooFast,
		GameStalled,
		RendererUnavailable,
		WaitingForDecoder,   // video mode: the next frame is not announced yet; the last real frame is held
	};

	// ------------------------------------------------------------------
	//  Pure helpers
	// ------------------------------------------------------------------

	inline double ClampIntervalMs( double flMs )
	{
		return std::min( std::max( flMs, kMinIntervalMs ), kMaxIntervalMs );
	}

	// The sorted copy's helpers. n is tiny (<= 8): insertion sort.
	inline int SortedCopy( const double *v, int n, double *s )
	{
		n = std::min( n, kIntervalWindow );
		for ( int i = 0; i < n; i++ )
		{
			int j = i;
			while ( j > 0 && s[ j - 1 ] > v[ i ] )
			{
				s[ j ] = s[ j - 1 ];
				j--;
			}
			s[ j ] = v[ i ];
		}
		return n;
	}

	// The TYPICAL arrival jitter of v[0..n) (0 for fewer than 3): the 75th percentile
	// (nearest rank) of the absolute deviation from the median. Low latency's margin;
	// a hitch or two in the window do not move it, unlike a worst-case deviation.
	inline double P75DevOf( const double *v, int n );

	// Median of v[0..n): the middle value, or the mean of the two middle ones
	// for an even count.
	inline double MedianOf( const double *v, int n )
	{
		if ( n <= 0 )
			return 0.0;
		double s[ kIntervalWindow ] = {};
		n = SortedCopy( v, n, s );
		return ( n & 1 ) ? s[ n / 2 ] : 0.5 * ( s[ n / 2 - 1 ] + s[ n / 2 ] );
	}

	inline double P75DevOf( const double *v, int n )
	{
		if ( n < 3 )
			return 0.0;
		n = std::min( n, kIntervalWindow );
		const double flMed = MedianOf( v, n );
		double d[ kIntervalWindow ] = {};
		for ( int i = 0; i < n; i++ )
			d[ i ] = std::fabs( v[ i ] - flMed );
		double s[ kIntervalWindow ] = {};
		SortedCopy( d, n, s );
		return s[ ( 3 * n + 3 ) / 4 - 1 ];     // ceil( 0.75 n ) - 1
	}

	// A robust spread of v[0..n): second-largest minus median, so one hitch in
	// the window does not count but a jittery game does. 0 for fewer than 3.
	inline double SpreadOf( const double *v, int n )
	{
		if ( n < 3 )
			return 0.0;
		double s[ kIntervalWindow ] = {};
		n = SortedCopy( v, n, s );
		return std::max( 0.0, s[ n - 2 ] - MedianOf( v, n ) );
	}

	// The output interval o in milliseconds, before the cost guard.
	//   Fixed : max(interval / n, 1 / refresh)  -- never faster than the display
	//   Target: 1 / min(target, refresh); target 0 = the display's refresh
	// bCapAtRefresh false (Pause at refresh rate off, on a backend that can show
	// it) drops the refresh from both: Fixed = interval / n, Target = the target
	// itself (0 still means the display's refresh).
	inline double OutputIntervalMs( Mode eMode, int nMultiplier, int nTargetFps, double flIntervalMs, double flRefreshHz, bool bCapAtRefresh = true )
	{
		const double flTickMs = 1000.0 / std::max( flRefreshHz, 1.0 );
		if ( eMode == Mode::Target )
		{
			const double flTarget = nTargetFps > 0
				? ( bCapAtRefresh ? std::min( double( nTargetFps ), flRefreshHz ) : double( nTargetFps ) )
				: flRefreshHz;
			return std::max( 1000.0 / std::max( flTarget, 1.0 ), kMinOutputMs );
		}
		const int n = std::max( nMultiplier, 1 );
		const double flOut = flIntervalMs / double( n );
		return bCapAtRefresh ? std::max( flOut, flTickMs ) : std::max( flOut, kMinOutputMs );
	}

	// The time the next extra-timer output frame is painted for: one output
	// interval after the previous one's, never in the past (a late wakeup does
	// not make up lost slots with a burst), and at once when there is no previous.
	// ulLastTarget is the previous TARGET (the presentNs the paint was given), NOT the
	// time the paint ended: anchored to the target a paint shorter than the interval does
	// not stretch the cadence (period o); anchored to the paint's end the period would be
	// o + paint time (a user measured 1 / (o + 1.05 ms): 335 -> ~247 fps). Only a tick
	// more than a whole interval late restarts the grid at now.
	inline Ns NextExtraTargetNs( Ns ulLastTarget, Ns ulNow, double flOutputMs )
	{
		if ( ulLastTarget == 0 )
			return ulNow;
		return std::max( ulLastTarget + Ns( flOutputMs * 1e6 ), ulNow );
	}

	// Low latency: the latest real interval minus the output interval, floored.
	inline double LowLatencyDelayMs( double flLatestIntervalMs, double flOutputMs )
	{
		return std::max( 0.0, flLatestIntervalMs - flOutputMs );
	}

	// Low latency's interval for D (2026-10-04): the SMOOTHED interval, unless the
	// latest real interval is genuinely early or late -- off the smoothed one by
	// more than max(2 ms, 15%) -- in which case D snaps to the latest. Using the
	// latest interval always made D jump from pair to pair with ordinary arrival
	// jitter (a steady 30 fps game capped by MangoHud arrives +-1 ms), so the
	// content time overshot the newest frame early and an output frame was lost.
	inline double LowLatencyIntervalMs( double flSmoothMs, double flLatestMs )
	{
		if ( flLatestMs <= 0.0 )
			return flSmoothMs;
		return std::fabs( flLatestMs - flSmoothMs ) > std::max( 2.0, 0.15 * flSmoothMs ) ? flLatestMs : flSmoothMs;
	}

	// Low latency's jitter margin (2026-10-04, redone): the TYPICAL arrival jitter
	// (P75DevOf), at most 1 ms and at most 20% of the interval, so a steady game pays
	// nothing and a jittery one at most a millisecond. There is deliberately NO paint-
	// lead term and no floor of one output interval: Low latency means minimal delay,
	// D = max(0, i - o) + this, and a real frame that lands late may leave one tick
	// repeating the previous image (Smoothness is the priority that never does).
	inline double LowLatencyMarginMs( double flJitterP75Ms, double flIntervalMs )
	{
		return std::min( std::max( flJitterP75Ms, 0.0 ), std::min( kLowLatencyMarginMaxMs, kLowLatencyMarginFrac * std::max( flIntervalMs, 0.0 ) ) );
	}

	// Smoothness: the median interval plus the margin.
	inline double SmoothnessMarginMs( double flIntervalMs, double flSpreadMs )
	{
		return std::min( std::max( kMinMarginMs, flSpreadMs ), 0.5 * flIntervalMs );
	}
	inline double SmoothnessDelayMs( double flIntervalMs, double flSpreadMs )
	{
		return flIntervalMs + SmoothnessMarginMs( flIntervalMs, flSpreadMs );
	}

	// How many generated frames per game interval the GPU budget allows:
	// floor((25% of the interval - estimate) / one synth); 0 = not even one;
	// INT_MAX = unknown (no guard). Costs < 0 = no timings.
	inline int MaxSynthsPerPair( double flIntervalMs, double flEstimateMs, double flSynthMs )
	{
		if ( flEstimateMs < 0.0 || flSynthMs < 0.0 )
			return INT_MAX;
		const double flRoom = kCostBudget * flIntervalMs - flEstimateMs;
		if ( flRoom <= 0.0 )
			return 0;
		const double flSynth = std::max( flSynthMs, 1e-4 );
		return int( std::min( std::floor( flRoom / flSynth + 1e-9 ), double( kMaxSynthsPerPair ) ) );
	}

	// A host-loop helper: which main-loop iterations may paint. On a fixed-refresh
	// display only the present-tick timer's ticks do (bLoopWantsPaint ==
	// bFromTickTimer). Under VRR a loop typically treats EVERY iteration as a tick
	// (a frame arrival paints at once) and a tearing surface paints on arrival too;
	// while generating, the output frames would then go out at arrival times,
	// bunched, with the content times in the wrong places. So while generating
	// (bGenerating) only timer ticks paint -- the display is still asked for
	// nothing (VRR stays on, the flip is simply a normal one at the tick), and
	// while passing through the loop behaves exactly as without frame generation.
	//
	// When the pacer runs its own output timer (ExtraTimer(): pauseAtRefresh false
	// and the output interval shorter than a tick, bExtra) ONLY that timer's ticks
	// paint -- the tick timer's ticks would add output frames at times that are
	// not the output cadence's.
	inline bool PaintTick( bool bGenerating, bool bFromTickTimer, bool bLoopWantsPaint, bool bExtra = false, bool bFromExtraTimer = false )
	{
		if ( bGenerating && bExtra )
			return bFromExtraTimer;
		return bGenerating ? bFromTickTimer : bLoopWantsPaint;
	}

	// Ratio of the game's interval to the output interval: > 1 means there is
	// room to generate; the multiplier the display would be fed.
	inline double OutputRatio( double flIntervalMs, double flOutputMs )
	{
		return flOutputMs > 0.0 ? flIntervalMs / flOutputMs : 0.0;
	}

	// ------------------------------------------------------------------
	//  Motion-blur window
	// ------------------------------------------------------------------
	//
	// Where, inside the current real pair, the motion-blur pass is to average: the
	// span [t0, t1] of the pair's own timeline (0 = the previous real frame, 1 = the
	// newest), the arguments of the renderer's
	//     recordSynthBlur( cb, prev, curr, out, t0, t1 )
	// (the interpolation-based motion-blur pass of framegen::Interpolator; prev/curr
	// are the pair the output is made from, i.e. Decision::prevId/currId, which for a
	// real-frame output with blur is the previous real frame and that frame).
	// pacing.h does not depend on that pass; this function only does the arithmetic,
	// so every host's blur logic is the same. The Pacer calls it for every output
	// and puts the result in Decision::t0/t1.
	//
	// The window always ENDS at the instant the output shows (t): a trailing shutter.
	// It needs no future frame, so it adds no delay -- a centred window would need
	// the NEXT pair for the output that is the real frame itself (t = 1). It never
	// leaves [0, 1]. `amount` is the shutter, 0..1 (clamped), by what it is measured in:
	//
	//   Relative::ShownFrame -- in OUTPUT intervals (the time one displayed frame is
	//     on screen). The window is [t - s*o/g, t] with o the output interval and g
	//     the game interval, i.e. for output m of M per real pair (t = m/M, o/g = 1/M)
	//     [(m - s)/M, m/M]; s = 1 tiles the pair exactly, s = 0.5 is a 180 degree
	//     shutter. Blur only (no interpolation, o = g, t = 1): [1 - s, 1]. A host whose
	//     t does not sit on m/M (a fractional cadence) gets the lower end clamped at 0:
	//     the window is cut at the pair's start, never moved.
	//   Relative::GameFrame  -- in REAL-frame intervals: the "film look", a shutter as
	//     long as a camera at the game's own rate. Window [a, a + L], L = amount,
	//     a = clamp(t - L, 0, 1 - L): the length is kept and the window is slid into
	//     the pair (for t < L it looks slightly ahead of t, and neighbouring outputs'
	//     windows overlap). The intervals are not used.
	//
	// amount <= 0 (or NaN), or an unusable interval for ShownFrame, is a point,
	// t0 == t1 == clamp(t): no blur. t is clamped first; NaN counts as 0.
	enum class BlurRelative : uint8_t { ShownFrame, GameFrame };

	struct BlurSpan
	{
		float t0 = 0.0f;
		float t1 = 0.0f;
	};

	inline BlurSpan BlurWindow( double t, double outputIntervalNs, double gameIntervalNs, double amount, BlurRelative eRelative )
	{
		auto Clamp01 = []( double v ) { return v != v ? 0.0 : std::min( std::max( v, 0.0 ), 1.0 ); };
		const double flT = Clamp01( t );
		BlurSpan w;
		w.t0 = w.t1 = float( flT );
		if ( !( amount > 0.0 ) )
			return w;
		const double flS = std::min( amount, 1.0 );
		if ( eRelative == BlurRelative::GameFrame )
		{
			const double flA = std::min( std::max( flT - flS, 0.0 ), 1.0 - flS );
			w.t0 = float( flA );
			w.t1 = float( flA + flS );
			return w;
		}
		if ( !( outputIntervalNs > 0.0 ) || !( gameIntervalNs > 0.0 ) )
			return w;
		w.t0 = float( Clamp01( flT - flS * outputIntervalNs / gameIntervalNs ) );
		return w;
	}

	// ------------------------------------------------------------------
	//  Interval estimator
	// ------------------------------------------------------------------

	// Fed one real-frame ARRIVAL time per frame. Not display latch times: those are
	// quantised to the refresh (+-7 ms for 60 fps on 144 Hz), arrival is not.
	class IntervalEstimator
	{
	public:
		void Clear()
		{
			m_nCount = 0;
			m_nHead = 0;
		}

		void AddInterval( Ns ulIntervalNs )
		{
			m_flMs[ m_nHead ] = double( ulIntervalNs ) / double( kNsPerMs );
			m_nHead = ( m_nHead + 1 ) % kIntervalWindow;
			m_nCount = std::min( m_nCount + 1, kIntervalWindow );
		}

		int  Count() const { return m_nCount; }
		bool Valid() const { return m_nCount >= m_nMin; }
		// Video (timestamps) mode trusts exact PTS deltas after one interval.
		void SetMinSamples( int n ) { m_nMin = std::max( n, 1 ); }

		// Median of what we have, clamped. 0 when there is nothing yet.
		double IntervalMs() const
		{
			if ( m_nCount == 0 )
				return 0.0;
			return ClampIntervalMs( MedianOf( m_flMs, m_nCount ) );
		}

		// Jitter of the recent intervals (SpreadOf), in milliseconds.
		double SpreadMs() const { return SpreadOf( m_flMs, m_nCount ); }
		// The 75th percentile of the absolute deviation from the median, ms.
		double JitterP75Ms() const { return P75DevOf( m_flMs, m_nCount ); }

	private:
		double m_flMs[ kIntervalWindow ] = {};
		int m_nCount = 0;
		int m_nHead = 0;
		int m_nMin = kMinSamples;
	};

	// The STEADY game interval the generate / pass-through decision is made on (the pacing
	// maths keeps IntervalEstimator's 8-sample median: it must follow the game frame to
	// frame; the decision must not). An exponential mean of the real intervals with a time
	// constant of kSteadyTauMs, i.e. about 0.3 s of frames, whatever the frame rate:
	//   * it starts as the median of the first kIntervalWindow intervals (as robust as the
	//     estimator), then each interval x moves it by  w = max( mean / tau, 1 / n ) :
	//     a per-FRAME weight of "one tau's worth of frames" (n is the interval count: a
	//     running mean while the history is young). Frame-weighted on purpose: the mean of
	//     the intervals is the true frame rate's reciprocal, a time-weighted mean of them
	//     over-reads the interval by 1 + cv^2 (6% at 25% jitter);
	//   * x is first clamped to [mean / kSteadyClamp, mean x kSteadyClamp] (2): one 50 ms
	//     hitch among 3.7 ms frames then moves it by about 1% (and it decays with tau), while
	//     a game that really drops from 300 to 150 fps still pulls it all the way in ~0.1 s.
	// Noise is about cv / sqrt( 2 tau / interval ): 0.8% at 10% jitter, 2% at 25% (270 fps).
	// (An EMA rather than a median over a 0.5..1 s window: O(1) with no storage, where such a
	// window holds up to ~1000 intervals at 1000 fps, and the clamp gives it the median's
	// robustness to a hitch. See "THE GENERATE / PASS DECISION" for the measurements.)
	class SteadyRate
	{
	public:
		void Clear()
		{
			m_nN = 0;
			m_flMs = 0.0;
			m_flSpanMs = 0.0;
		}

		void AddInterval( double flIntervalMs )
		{
			const double x = ClampIntervalMs( flIntervalMs );
			m_flSpanMs += x;
			if ( m_nN < kIntervalWindow )
			{
				m_flSeed[ m_nN++ ] = x;
				m_flMs = MedianOf( m_flSeed, m_nN );
				return;
			}
			m_nN = std::min( m_nN + 1, 1 << 20 );
			const double xc = std::min( std::max( x, m_flMs / kSteadyClamp ), m_flMs * kSteadyClamp );
			const double w = std::min( 1.0, std::max( m_flMs / kSteadyTauMs, 1.0 / double( m_nN ) ) );
			m_flMs += w * ( xc - m_flMs );
		}

		// Re-seed the mean on a step (see kStepRatio); keeps the young-history seed state.
		void Snap( double flMs ) { if ( m_nN > kIntervalWindow ) m_flMs = ClampIntervalMs( flMs ); }

		bool   Valid() const { return m_nN >= kMinSamples; }
		// Past the seeding median and covering one time constant of frames: noise of about
		// 1% at 10% jitter, not the 4-sample median's ~6%. The first generate / pass
		// decision is only committed once this holds (see "THE BAND").
		bool   Mature() const { return m_nN > kIntervalWindow && m_flSpanMs >= kSteadyTauMs; }
		double IntervalMs() const { return m_nN == 0 ? 0.0 : ClampIntervalMs( m_flMs ); }

	private:
		double m_flSeed[ kIntervalWindow ] = {};
		double m_flMs = 0.0;
		double m_flSpanMs = 0.0;             // the (clamped) intervals added since Clear, summed
		int    m_nN = 0;
	};

	// ------------------------------------------------------------------
	//  The mouse turn
	// ------------------------------------------------------------------

	// Relative mouse motion, in the device's counts, with its time on the pacer's clock.
	struct MouseEvent
	{
		Ns    tNs = 0;
		float dx = 0.0f, dy = 0.0f;
	};

	// The interpolated picture is turned as a whole by what the mouse has done since:
	//   turn = strength x k x [ N(T) - ((1 - t) N(A - L) + t N(B - L)) ]
	// N(x): the summed counts up to x; k: px at the picture's centre per count; L: the game's lag;
	// A, B: the pair's arrivals; T: the instant the shown view is of; strength: 0 .. the host's
	// amount. This class keeps N and T and learns k and L from the renderer's camera fits. L is
	// kept in candidate steps, which are a share of the game's frame interval. What is learned
	// survives Pacer::Reset(); another stream or format forgets it.
	class MouseTurn
	{
	public:
		// Every paint; V: when it is shown. bOn: Inputs::mouseTurn. Not on or not captured: the
		// events are dropped. flAmount: Inputs::mouseAmount.
		void Paint( bool bOn, bool bCaptured, const MouseEvent *pEv, int nEv, int64_t nNow, int64_t V, float flCatchUp, float flAmount )
		{
			// (After a raw paint the ramp starts from this one.)
			const double flDtMs = m_bPainted && !m_bRaw ? std::min( std::max( double( nNow - m_nPaintAt ) / 1e6, 0.0 ), 50.0 ) : 0.0;
			m_bRaw = false;
			if ( !m_bPainted || nNow - m_nPaintAt > kMousePauseNs )
				m_bTimed = false;
			m_bPainted = true;
			m_nPaintAt = nNow;
			m_bOn = bOn;
			if ( !bOn || !bCaptured )
			{
				m_nFrom = INT64_MAX;
				m_bBlock = false;
			}
			else
			{
				if ( m_nFrom == INT64_MAX )
					m_nFrom = nNow;
				for ( int i = 0; pEv && i < nEv; i++ )
					Add( pEv[ i ] );
			}
			m_flAmount = std::isfinite( flAmount ) ? std::min( std::max( double( flAmount ), 0.0 ), 1.0 ) : 0.0;
			const double flTo = bOn && Wanted() ? m_flAmount : 0.0;
			m_flStrength = !bOn ? 0.0 : m_flStrength < flTo ? std::min( m_flStrength + flDtMs / kMouseRampUpMs, flTo ) :
				std::max( m_flStrength - flDtMs / kMouseRampDownMs, flTo );

			// T = V - max((1 - catchUp) L, lead), never above now, never going back.
			if ( !m_bTimed )
			{
				m_flLead = 0.0;
				m_nT = INT64_MIN;
				m_bTimed = true;
			}
			const double x = std::max( 0.0, double( V - nNow ) + kMouseLeadNs );
			m_flLead = std::max( x, m_flLead - kMouseLeadFall * ( m_flLead - x ) );
			const double c = std::isfinite( flCatchUp ) ? std::min( std::max( double( flCatchUp ), 0.0 ), 1.0 ) : 0.0;
			const int64_t nBack = int64_t( std::llround( std::max( ( 1.0 - c ) * double( LagNs() ), m_flLead ) ) );
			m_nT = std::max( m_nT, std::min( nNow, V - nBack ) );
		}

		// This paint shows raw real frames (no turn is possible): generating again, the turn
		// fades in instead of throwing the view forward.
		void Raw()
		{
			m_flStrength = 0.0;
			m_bRaw = true;
		}

		// flIntervalMs: the game's steady frame interval (0: not known yet).
		void Arrived( uint64_t ulId, int64_t nArrival, double flIntervalMs )
		{
			// (Only a real change of the frame rate: following every wobble would make the turn wobble.)
			const int64_t nStep = std::max( int64_t( flIntervalMs * 1e6 / kMouseLagsPer ), kMouseLagMinNs );
			if ( flIntervalMs > 0.0 && std::llabs( nStep - m_nLagStep ) > m_nLagStep / 20 )
				m_nLagStep = nStep;
			if ( m_nArr == kMouseArrivals )
			{
				for ( int i = 1; i < m_nArr; i++ )
					m_Arr[ i - 1 ] = m_Arr[ i ];
				m_nArr--;
			}
			m_Arr[ m_nArr++ ] = Arrival{ ulId, nArrival };
		}

		// A cut: no fit reaches across it, T starts afresh. The calibration stays.
		void Cut()
		{
			m_nArr = 0;
			m_bBlock = false;
			m_bTimed = false;
		}

		// Switched off for a while: nothing reaches across the gap, the turn fades in again, what was learned stays.
		void Pause()
		{
			Cut();
			Raw();
			m_nFrom = INT64_MAX;            // the motion in between never came
		}

		// Another game.
		void Forget()
		{
			Cut();
			m_Cal = Calibration();
		}

		// The renderer's camera fit of the pair prev -> curr (px at the centre), some frames late.
		void Fit( uint64_t ulPrevId, uint64_t ulCurrId, double sx, double sy, bool bValid, double flWidth )
		{
			// Both ids known and in order; not necessarily neighbours (a game faster than the paints).
			int i = m_nArr - 1;
			while ( i >= 0 && m_Arr[ i ].id != ulCurrId )
				i--;
			int j = i - 1;
			while ( j >= 0 && m_Arr[ j ].id != ulPrevId )
				j--;
			const int64_t a = j >= 0 ? m_Arr[ j ].t : 0;
			const int64_t b = j >= 0 ? m_Arr[ i ].t : 0;
			// Unknown or out of order, invalid, or a span the pointer was not captured for
			// (or older than the store): never a sample.
			if ( j < 0 || !bValid || !std::isfinite( sx ) || !std::isfinite( sy ) || !( flWidth > 0.0 ) || m_nFrom == INT64_MAX ||
				a - ( kMouseLags - 1 ) * m_nLagStep < m_nFrom )
			{
				m_bBlock = false;
				return;
			}
			m_Cal.nFits++;
			// The quick gate. ponytail: sideways only, so a game's pitch limit does not close it.
			double x0, y0, x1, y1;
			Sum( a - LagNs(), x0, y0 );
			Sum( b - LagNs(), x1, y1 );
			if ( ulPrevId != m_ulBlockLast )
				m_flGateShould = m_flGateDid = 0.0;
			m_flGateShould += m_Cal.k * ( x1 - x0 );
			m_flGateDid += sx;
			const double flShould = std::fabs( m_flGateShould );
			if ( flShould > kMouseGatePx * flWidth )
			{
				m_Cal.nStill = std::fabs( m_flGateDid ) < std::min( kMouseGateShare * flShould, kMouseGateStill * flWidth ) ? std::min( m_Cal.nStill + 1, 2 ) : 0;
				if ( m_Cal.nStill == 0 )
					m_Cal.bShut = false;
				else if ( m_Cal.nStill == 2 )
					m_Cal.bShut = true;
				m_flGateShould = m_flGateDid = 0.0;
			}
			if ( m_Cal.bShut )
			{
				m_bBlock = false;          // nothing is learned or judged while the picture stands
				m_ulBlockLast = ulCurrId;
				return;
			}
			if ( !m_bBlock || ulPrevId != m_ulBlockLast )
			{
				m_bBlock = true;
				m_nBlockStart = a;
				m_flBlockX = m_flBlockY = 0.0;
			}
			m_ulBlockLast = ulCurrId;
			m_flBlockX += sx;
			m_flBlockY += sy;
			if ( b - m_nBlockStart >= kMouseBlockNs )
			{
				Learn( m_nBlockStart, b, m_flBlockX, m_flBlockY, flWidth );
				m_bBlock = false;
			}
		}

		// The turn of the picture at t of the pair with arrivals a, b.
		void Turn( int64_t a, int64_t b, double t, float &outX, float &outY ) const
		{
			outX = outY = 0.0f;
			if ( !( m_flStrength > 0.0 ) )
				return;
			const int64_t L = LagNs();
			double x, y, xa, ya, xb, yb;
			Sum( m_nT, x, y );
			Sum( a - L, xa, ya );
			Sum( b - L, xb, yb );
			const double k = m_flStrength * m_Cal.k;
			outX = float( k * ( x - ( xa + t * ( xb - xa ) ) ) );
			outY = float( ( m_Cal.bInverted ? -k : k ) * ( y - ( ya + t * ( yb - ya ) ) ) );
		}

		// The whole turn of the pair with arrivals a, b: how far the mouse moved the content between them.
		void PairTurn( int64_t a, int64_t b, float &outX, float &outY ) const
		{
			outX = outY = 0.0f;
			if ( !m_bOn || !( m_flAmount > 0.0 ) || !Wanted() )
				return;
			double xa, ya, xb, yb;
			Sum( a - LagNs(), xa, ya );
			Sum( b - LagNs(), xb, yb );
			outX = float( m_Cal.k * ( xb - xa ) );
			outY = float( ( m_Cal.bInverted ? -m_Cal.k : m_Cal.k ) * ( yb - ya ) );
		}

		// Is a turn in play (so a real frame that is shown must not end the painting)?
		bool Active() const { return m_bOn && ( m_flStrength > 0.0 || ( m_flAmount > 0.0 && Wanted() ) ); }

		bool     Ready() const { return m_Cal.bReady; }
		double   Strength() const { return m_flStrength; }
		double   Gain() const { return m_Cal.k; }           // in use
		bool     Inverted() const { return m_Cal.bInverted; }
		int64_t  LagNs() const { return int64_t( m_Cal.flLag * double( m_nLagStep ) ); }   // in use
		double   Match() const { return m_Cal.est.Match( m_Cal.est.nLag ); }   // the estimate's
		uint32_t Fits() const { return m_Cal.nFits; }

	private:
		struct Entry { int64_t t, tFirst; double x, y; };
		struct Arrival { uint64_t id; int64_t t; };
		struct Estimate                          // keeps learning
		{
			double sxx[ kMouseLags ] = {};
			double sxy[ kMouseLags ] = {};
			double syy = 0.0, info = 0.0, k = 0.0;
			int    nLag = kMouseLagStart;
			double Match( int c ) const
			{
				const double d = sxx[ c ] * syy;
				return d > 0.0 ? sxy[ c ] * sxy[ c ] / d : 0.0;
			}
		};
		struct Block                             // the counts at each lag and the measured shift, per kMouseBlockNs
		{
			int64_t end = INT64_MIN;
			double  x[ kMouseLags ] = {}, y[ kMouseLags ] = {}, sx = 0.0, sy = 0.0;
		};
		struct Calibration
		{
			Estimate est;
			// IN USE: the estimate's while that is good, kept while it is not.
			double   k = 0.0;
			int      nLag = kMouseLagStart;
			double   flLag = kMouseLagStart;    // the same, between the candidates
			double   vxy = 0.0, vyy = 0.0;      // the vertical axis against k
			bool     bReady = false, bInverted = false, bShut = false;
			int      nStill = 0;
			double   flFollow = 0.0;            // 0 .. kMouseFollow
			uint32_t nFits = 0;
		};

		// Not while the game sends no frames (a loading screen, a freeze): the still picture must
		// not go on sliding with the mouse, nor be painted for ever. (After a cut no arrival is known.)
		bool Wanted() const
		{
			return m_nFrom != INT64_MAX && m_Cal.bReady && !m_Cal.bShut &&
				!( m_nArr > 0 && m_nPaintAt - m_Arr[ m_nArr - 1 ].t > kMouseStaleNs );
		}

		const Entry &At( int i ) const { return m_Ring[ ( m_nHead + i ) % kMouseRing ]; }

		void Add( const MouseEvent &e )
		{
			if ( !std::isfinite( e.dx ) || !std::isfinite( e.dy ) )
				return;
			int64_t t = int64_t( e.tNs );
			if ( m_nRing > 0 )
			{
				Entry &last = m_Ring[ ( m_nHead + m_nRing - 1 ) % kMouseRing ];
				t = std::max( t, last.t );          // an out-of-order stamp is clamped
				if ( t - last.tFirst < kMouseMergeNs )
				{
					last.t = t;
					m_flX = last.x += e.dx;
					m_flY = last.y += e.dy;
					return;
				}
			}
			m_flX += e.dx;
			m_flY += e.dy;
			if ( m_nRing == kMouseRing )
			{
				if ( m_nFrom != INT64_MAX )
					m_nFrom = std::max( m_nFrom, At( 0 ).t );
				m_nHead = ( m_nHead + 1 ) % kMouseRing;
				m_nRing--;
			}
			m_Ring[ ( m_nHead + m_nRing++ ) % kMouseRing ] = Entry{ t, t, m_flX, m_flY };
		}

		// N(T).
		void Sum( int64_t T, double &x, double &y ) const
		{
			x = y = 0.0;
			if ( m_nRing == 0 )
				return;
			int lo = 0, hi = m_nRing;               // the first entry at or after T
			while ( lo < hi )
			{
				const int m = ( lo + hi ) / 2;
				if ( At( m ).t < T )
					lo = m + 1;
				else
					hi = m;
			}
			const Entry &e = At( std::min( lo, m_nRing - 1 ) );
			x = e.x;
			y = e.y;
			if ( lo == 0 || lo == m_nRing )
				return;
			const Entry &p = At( lo - 1 );
			const int64_t s = std::max( p.t, e.t - kMouseSpreadNs );
			const double f = T <= s ? 0.0 : double( T - s ) / double( e.t - s );
			x = p.x + f * ( e.x - p.x );
			y = p.y + f * ( e.y - p.y );
		}

		// One block (start, end] with the measured shift S: judged with what is in use, then learned.
		// Both from the CHANGE of speed since the block right before it: next to a wall the player's
		// own steps move the picture far more than the mouse does, but evenly, or at other moments.
		void Learn( int64_t nStart, int64_t nEnd, double Sx, double Sy, double flWidth )
		{
			const double f = double( kMouseBlockNs ) / double( nEnd - nStart );
			Block b;
			b.end = nEnd;
			b.sx = f * Sx;
			b.sy = f * Sy;
			for ( int c = 0; c < kMouseLags; c++ )
			{
				double x0, y0, x1, y1;
				Sum( nStart - c * m_nLagStep, x0, y0 );
				Sum( nEnd - c * m_nLagStep, x1, y1 );
				b.x[ c ] = f * ( x1 - x0 );
				b.y[ c ] = f * ( y1 - y0 );
			}
			std::swap( b, m_Before );
			if ( b.end != nStart )
				return;
			bool bMoved = false;
			for ( int c = 0; c < kMouseLags; c++ )
			{
				b.x[ c ] = m_Before.x[ c ] - b.x[ c ];
				b.y[ c ] = m_Before.y[ c ] - b.y[ c ];
				bMoved = bMoved || b.x[ c ] != 0.0;
			}
			if ( !bMoved )
				return;                     // a steady mouse says nothing
			const double dx = m_Before.sx - b.sx, dy = m_Before.sy - b.sy;
			Calibration &m = m_Cal;
			Estimate &e = m.est;

			// Is the measured change nearer to the predicted one than to none at all? Heavy-tailed:
			// one that is far from both (the wall) says next to nothing.
			if ( m.k != 0.0 )
			{
				const double s = kMouseFollowNoise * flWidth, d = dx - m.k * b.x[ m.nLag ];
				const double q = std::log( ( s * s + dx * dx ) / ( s * s + d * d ) );
				m.flFollow = std::min( std::max( m.flFollow + std::min( std::max( q, -kMouseFollowStep ), kMouseFollowStep ), 0.0 ), kMouseFollow );
				if ( m.bReady ? m.flFollow <= 0.0 : m.flFollow >= kMouseFollow )
				{
					m.bReady = !m.bReady;
					Restart();
				}
			}

			// The estimate, on the changes too. A block weighs at most one unit of information, and
			// new information pushes old out. Returns how much of the old to keep; w: the block's weight.
			const double s0 = kMouseNoise * flWidth;
			auto Weigh = [s0]( double S, double p, double &w, double &u )
			{
				w = 1.0 / ( s0 * s0 + S * S + p * p );
				u = w * std::max( S * S, p * p );
				return kMouseMemory / ( kMouseMemory + u );
			};
			double w, u;
			const double l = Weigh( dx, e.k * b.x[ e.nLag ], w, u );
			for ( int c = 0; c < kMouseLags; c++ )
			{
				e.sxx[ c ] = l * e.sxx[ c ] + w * b.x[ c ] * b.x[ c ];
				e.sxy[ c ] = l * e.sxy[ c ] + w * b.x[ c ] * dx;
			}
			e.syy = l * e.syy + w * dx * dx;
			e.info = l * e.info + u;
			int nBest = 0;
			for ( int c = 1; c < kMouseLags; c++ )
				if ( e.Match( c ) > e.Match( nBest ) )
					nBest = c;
			if ( 1.0 - e.Match( nBest ) < kMouseLagSwitch * ( 1.0 - e.Match( e.nLag ) ) )
				e.nLag = nBest;
			e.k = e.sxx[ e.nLag ] > 0.0 ? e.sxy[ e.nLag ] / e.sxx[ e.nLag ] : 0.0;
			// Into use. Only k < 0: the mouse to the right moves the content to the left. That
			// halves the chance matches, and a turn the wrong way cannot happen. Chance matches come
			// from spectating: one is seldom near the factor that was in use (bFar: twice the
			// information), and with a nearly still hand it is absurdly large (kMouseMaxGain).
			const bool bFar = m.k != 0.0 && !( e.k / m.k > 0.5 && e.k / m.k < 2.0 );
			if ( e.info >= kMouseReadyInfo && Match() < kMouseLost )
				Restart();                         // that motion was not the mouse
			else if ( e.info >= ( bFar ? 2.0 : 1.0 ) * kMouseReadyInfo && e.k < 0.0 && e.k > -kMouseMaxGain * flWidth && Match() >= ( m.k != 0.0 && !m.bReady ? kMouseAgain : kMouseReady ) && Settled() )
			{
				if ( !m.bReady )
					m.flFollow = kMouseFollow;
				m.bReady = true;
				m.k = e.k;
				m.nLag = e.nLag;
				// The top of the parabola through the match at the best lag and its neighbours.
				const int c = std::min( std::max( e.nLag, 1 ), kMouseLags - 2 );
				const double q0 = e.Match( c - 1 ), q1 = e.Match( c ), q2 = e.Match( c + 1 ), q = q0 - 2.0 * q1 + q2;
				m.flLag = q < 0.0 ? std::min( std::max( c + 0.5 * ( q0 - q2 ) / q, m.nLag - 0.5 ), m.nLag + 0.5 ) : m.nLag;
				m.flLag = std::max( m.flLag, 0.0 );
			}
			// One gain for both axes: the vertical motion only says its sign. Not from a picture
			// that does not follow; before anything is in use, against the estimate.
			if ( m.k != 0.0 && !m.bReady )
				return;
			const double p = m.k != 0.0 ? m.k * b.y[ m.nLag ] : e.k * b.y[ e.nLag ];
			const double lv = Weigh( dy, p, w, u );
			m.vxy = lv * m.vxy + w * p * dy;
			m.vyy = lv * m.vyy + w * p * p;
			if ( m.vyy >= kMouseInvertMin )
				m.bInverted = m.vxy < -kMouseInverted * m.vyy;
		}

		// Is the lag settled? Every lag that explains the changes about as well as the one taken must lie near it and give about the same
		// factor: a single movement can fit almost any lag, each with a factor of its own.
		bool Settled() const
		{
			const Estimate &e = m_Cal.est;
			const double r = ( 1.0 - e.Match( e.nLag ) + kMouseRivalFit ) * std::exp( kMouseRival / e.info );
			for ( int c = 0; c < kMouseLags; c++ )
			{
				if ( 1.0 - e.Match( c ) + kMouseRivalFit >= r )
					continue;
				const double k = e.sxx[ c ] > 0.0 ? e.sxy[ c ] / e.sxx[ c ] / e.k : 0.0;
				if ( std::abs( c - e.nLag ) > kMouseLagsPer || k > kMouseRivalGain || k < 1.0 / kMouseRivalGain )
					return false;
			}
			return true;
		}

		// The estimate starts afresh; what is in use stays.
		void Restart()
		{
			m_Cal.est = Estimate();
			m_Cal.est.nLag = m_Cal.nLag;
		}

		Entry    m_Ring[ kMouseRing ] = {};
		int      m_nHead = 0, m_nRing = 0;
		double   m_flX = 0.0, m_flY = 0.0;        // N after the newest event
		int64_t  m_nFrom = INT64_MAX;             // every event since this time is in the store (MAX: not captured)
		Arrival  m_Arr[ kMouseArrivals ] = {};
		int      m_nArr = 0;
		bool     m_bBlock = false;
		uint64_t m_ulBlockLast = 0;
		int64_t  m_nBlockStart = 0;
		int64_t  m_nLagStep = kMouseLagMinNs;     // between candidate lags
		Block    m_Before;                        // the last whole block
		double   m_flBlockX = 0.0, m_flBlockY = 0.0;
		double   m_flGateShould = 0.0, m_flGateDid = 0.0;   // the gate's run of pairs, px
		Calibration m_Cal;
		bool     m_bOn = false, m_bPainted = false, m_bTimed = false, m_bRaw = false;
		int64_t  m_nPaintAt = 0;
		int64_t  m_nT = INT64_MIN;                // the instant the last paint's view is of
		double   m_flLead = 0.0;                  // ns
		double   m_flStrength = 0.0, m_flAmount = 0.0;
	};

	// ------------------------------------------------------------------
	//  The pacer
	// ------------------------------------------------------------------

	// What the real frames look like (size and pixel format, in whatever encoding
	// the host likes: a DRM fourcc, a VkFormat); a change is a reset, because two
	// differently shaped frames cannot be blended.
	struct FrameFormat
	{
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t format = 0;
		bool operator==( const FrameFormat &o ) const { return width == o.width && height == o.height && format == o.format; }
		bool operator!=( const FrameFormat &o ) const { return !( *this == o ); }
	};

	class Pacer
	{
	public:
		// Everything the host reads fresh at each paint.
		struct Inputs
		{
			Ns     now = 0;            // the clock, for gaps, probes and status
			Ns     presentNs = 0;       // V: the time this paint's image is shown (0 = now)
			Mode   mode = Mode::Fixed;
			int    multiplier = 2;     // Fixed: 2..kMaxN
			int    targetFps = 0;      // Target: 0 = the display's refresh, else 30..1000
			Priority priority = Priority::LowLatency;
			double refreshHz = 60.0;   // the refresh the present-tick timer paces against
			// "Pause at refresh rate" (true = capped at the refresh, the default) and
			// whether the host can show a present between ticks (a nested Wayland window,
			// a tearing flip). The cap applies unless the switch is off AND it can.
			bool   pauseAtRefresh = true;
			bool   canExceedRefresh = false;
			// "Limit to GPU speed" (the cost guard). false: costs are still read, but
			// the guard never caps the output, never passes through (CostGuard) and
			// never probes; switching it off lifts a cap at once.
			bool   costGuard = true;
			float  estimateMs = -1.0f; // RenderStatus::lastEstimateMs, < 0 = n/a
			float  synthMs = -1.0f;    // RenderStatus::lastSynthMs, < 0 = n/a
			uint32_t costSeq = 0;      // RenderStatus::costSeq: changes with every new measurement
			bool   rendererOk = true;  // RenderStatus::reason == Ok

			// --- the three features, each owning one dimension of the content timeline ---
			// Frame generation: WHICH INSTANTS get an output frame (the cadence). false =
			// off: one output per real frame, at that frame's own time (plus the delay
			// below); mode/multiplier/targetFps/priority/pauseAtRefresh are then unused.
			// With frame generation off, no blur and no delay the pacer is a pure
			// pass-through (Reason::Off, inert).
			bool   frameGen = true;
			// Lag-spike buffer: HOW FAR BEHIND real time frames are shown, sized from the
			// game's own frame-time spikes (see "THE LAG-SPIKE BUFFER"). Added to the base delay
			// (Low latency / Smoothness while frame generation is on, 0 while it is off).
			LagBufferSettings lagBuffer;
			// A fixed extra delay on top of the buffer (a host's manual hook; 0 = none). A
			// change is followed at once (the content time never goes backwards).
			Ns     extraDelayNs = 0;
			// Motion blur: WHAT EACH OUTPUT SHOWS OVER TIME (the shutter window, ending at
			// the output's content time). Active when blur && blurAmount > 0 &&
			// blurSamples >= 2. blurSamples only enters the cost guard (each output
			// costs blurSamples synths); the pacer returns the window, the renderer
			// averages it (recordSynthBlur).
			bool   blur = false;
			int    blurSamples = 0;
			double blurAmount = 0.5;   // 0..1, the shutter (see BlurWindow)
			BlurRelative blurRelative = BlurRelative::ShownFrame;

			// --- the mouse turn (see MouseTurn) ---
			// Turn the finished picture by what the mouse has done since its frames. Only
			// while generating; needs OnCameraFit. false: the events are ignored.
			bool   mouseTurn = false;
			// The relative motion since the last paint, handed over at EVERY paint.
			const MouseEvent *mouse = nullptr;
			int    mouseCount = 0;
			bool   pointerCaptured = false;    // the mouse steers the camera
			// 0..1: how much of the game's own lag the turn removes on top of the pacer's delay.
			float  mouseCatchUp = 0.0f;
			// 0..1: how much of the turn is shown (followed smoothly; 0 decides as if the feature
			// were off, but it stays calibrated).
			float  mouseAmount = 1.0f;

			// --- video / timestamps mode (only read after OnFrame; see the header) ---
			// The media clock: PTS p is to be shown at V = mediaOffsetNs + p / playbackRate.
			// Read fresh at each paint (a rate change or an A/V trim takes effect at once).
			int64_t mediaOffsetNs = 0;
			double  playbackRate = 1.0;
		};

		// What to do for this paint.
		struct Decision
		{
			uint64_t newestId = 0;     // the newest real frame (the renderer copies it into its ring on first sight)
			uint64_t prevId = 0;       // the pair the output is made from (0 when showing a real frame as it is, see t0/t1)
			uint64_t currId = 0;
			uint64_t outId = 0;        // the output frame's identity: the same outId is the same image
			float    t = 1.0f;         // the content instant this output shows, in the pair's own time: (0,1) a point between prevId and currId; 1: a real frame
			// THE HOST'S ONE RENDERER CALL. prevId != 0: recordSynthBlur( prev, curr, out, t0, t1 )
			// with the pair (prevId, currId); it collapses to recordSynth( t1 ) when t0 == t1
			// (no blur), and to the real frame when t1 is 1 and curr is shown. prevId == 0:
			// no renderer work, show the real frame showId. t0 == t1 == t when blur is off;
			// with blur [t0, t1] is BlurWindow() of t (it ends at t, except the film look
			// near the start of a pair, which slides the window into the pair).
			float    t0 = 1.0f;
			float    t1 = 1.0f;
			uint64_t showId = 0;       // the real frame to show when prevId == 0 (the newest, unless a lag-spike buffer delays)
			bool inert = false;        // the renderer does nothing at all (not even the ring copy)
			bool reset = false;        // reset the renderer (forget its previous real frames) BEFORE this paint
			bool repaintNext = false;  // another output is due: paint again at the next present tick
			bool newOutput = false;    // this paint presents a new output frame (counted in presentedFps)
			// A cadence-skip tick (the output interval is longer than a tick and no
			// new output is due): nothing to paint or commit, the display keeps the last
			// buffer. Only ever set when OnPaint() was told the paint is skippable. The
			// pacer consumed nothing: the next paint sees the same fresh real frame.
			bool skip = false;
			// The mouse turn: how far the content at the picture's centre is to be moved,
			// full-resolution px, right / down positive (framegen::Turn; 0, 0 = none).
			float turnX = 0.0f;
			float turnY = 0.0f;
			// How far the mouse moved the content between the pair's two frames, same units (0, 0:
			// no pair, or no turn in play). For recordEstimate of the decision's pair (without it nothing turns).
			float pairTurnX = 0.0f;
			float pairTurnY = 0.0f;
		};

		// Status, for a host's HUD / log (TakeStatus).
		struct Report
		{
			float  gameFps = 0.0f;
			float  presentedFps = 0.0f;
			float  effectiveMultiplier = 0.0f; // presented / game while generating
			float  targetFps = 0.0f;           // Target mode: the rate aimed for (clamped to the refresh), else 0
			int    chosenN = 0;                // Fixed: the multiplier; Target: 0
			int    activeN = 0;                // round(effective multiplier), >= 2 while generating, else 0
			float  delayMs = 0.0f;             // D, the total delay (base + the buffer)
			bool   cappedAtRefresh = true;     // the output is capped at the refresh (Pause at refresh rate, or a backend that cannot go past it)
			Reason reason = Reason::Normal;
			// Each feature separately, for its own settings line.
			bool   fgActive = false;           // frame generation is on and generating (not passing through)
			bool   blurActive = false;         // motion blur is applied
			float  blurWindowMs = 0.0f;        // the last window's length in ms of content time (0 = a point)
			int    blurSamples = 0;            // Inputs::blurSamples while blurActive, else 0
			float  bufferDelayMs = 0.0f;       // the lag-spike buffer's part of delayMs (the live ramped buffer + Inputs::extraDelayNs)
			float  bufferTargetMs = 0.0f;      // what the buffer is ramping toward (0 with the buffer off)
			float  lastSpikeMs = 0.0f;         // the size of the newest spike inside the look-back window (0 = none)
			int    spikesInWindow = 0;         // spikes inside the window that size the buffer
			int    outliersIgnored = 0;        // spikes inside the window larger than maxBufferMs: ignored for sizing
			int    historyFrames = kHistory;   // HistoryDepth(): real frames the host keeps (and UI-protection clean copies)
			// THE STEADY "GENERATING" SIGNAL, for a HUD that must not flicker. fgActive / activeN
			// follow the pacer's instantaneous state; these two say whether frame generation is
			// adding frames:
			//   generating       -- fgActive (the plan is Generate, frame generation on, not a
			//                       pass-through) AND a generated frame (t < 1 from a pair) was
			//                       presented within the last ~1 s (kGeneratingRecentNs). NO
			//                       multiplier gate: any generated frame counts, so a paint-limited
			//                       output at ~1.1x-1.3x does not flip. Never true while passing
			//                       through; a blur window on a real frame is not a generated one.
			//   steadyMultiplier -- presented outputs per real frame over the last ~1 s of status
			//                       windows (kGeneratingWindowNs), 0 until a window has real frames.
			//                       Informational: it does not gate `generating`.
			float  steadyMultiplier = 0.0f;
			bool   generating = false;
			// The mouse turn: calibrated, its strength (0 .. mouseAmount), the learned px per count
			// and lag, how well what is being learned explains the picture's changes of speed
			// (r squared), the last output's turn and
			// the camera fits used since the last new stream or format.
			bool   mouseReady = false;
			float  mouseStrength = 0.0f;
			float  mouseGain = 0.0f;
			float  mouseLagMs = 0.0f;
			float  mouseMatch = 0.0f;
			float  mouseTurnPx = 0.0f;
			uint32_t mouseFits = 0;
		};

		// The renderer's camera fit of the pair prevId -> currId (framegen::CameraFit), as
		// soon as the host has it.
		void OnCameraFit( uint64_t ulPrevId, uint64_t ulCurrId, float flShiftX, float flShiftY, bool bValid )
		{
			m_Mouse.Fit( ulPrevId, ulCurrId, flShiftX, flShiftY, bValid, double( m_Format.width ) );
		}

		// Is the output capped at the refresh rate under these inputs?
		static bool CapAtRefresh( const Inputs &in )
		{
			return in.pauseAtRefresh || !in.canExceedRefresh;
		}

		// Frame generation was switched off/on, or a new session: forget everything,
		// the next paint is "untracked" and starts clean. Only what the mouse turn
		// has learned stays: it is mostly the same game that goes on (OnArrival()
		// forgets it if not).
		void Reset()
		{
			Pacer fresh;
			fresh.m_Mouse = m_Mouse;
			fresh.m_Mouse.Pause();
			fresh.m_ulStreamKey = m_ulStreamKey;
			fresh.m_Format = m_Format;
			*this = fresh;
		}

		// The real frames cannot take part right now (a fade, a menu on top, no
		// frame at all): the previous real frames must not be used for the next pair.
		void Discontinuity()
		{
			DropHistory( Cause::Other, false );
			m_ulNewestId = 0;
			m_bPending = false;
			if ( m_bPts )
				m_bHaveArrival = false;   // the next PTS is on a new timeline: no interval across a seek
		}

		// VIDEO MODE: a decoded frame, announced in presentation order, with its PTS in
		// nanoseconds (any origin, the media clock in Inputs maps it to V). Frames may be
		// announced AHEAD of the one on screen (up to kVideoLookahead; false = full, announce it
		// again later -- WantsFrame() says); the pacer promotes each when its time comes and
		// reports it in Decision::newestId, where the renderer copies it. A new stream key or
		// FrameFormat is a reset; a PTS that goes backwards is an implicit seek (a reset); an
		// equal PTS is a duplicate and ignored. Mixing with OnArrival resets.
		bool OnFrame( uint64_t ulFrameId, Ns ptsNs, uint64_t ulStreamKey, const FrameFormat &format )
		{
			if ( !m_bPts )
			{
				if ( m_bHaveStream )
					DropHistory( Cause::Stream, true );
				m_bPts = true;
			}
			else if ( m_bHaveStream && ( ulStreamKey != m_ulStreamKey || format != m_Format ) )
			{
				DropHistory( Cause::Stream, true );
				m_bHaveArrival = false;
			}
			m_Est.SetMinSamples( 1 );
			if ( m_bHaveArrival )
			{
				if ( ptsNs == m_ulLastArrival )
					return true;
				if ( ptsNs < m_ulLastArrival )
					DropHistory( Cause::Other, false );
				else if ( m_nPend >= kVideoLookahead )
					return false;
				else
					m_Est.AddInterval( ptsNs - m_ulLastArrival );
			}
			if ( m_nPend >= kVideoLookahead )
				return false;
			m_Pend[ m_nPend++ ] = HistFrame{ ulFrameId, int64_t( ptsNs ) };
			m_ulStreamKey = ulStreamKey;
			m_Format = format;
			m_bHaveStream = true;
			m_ulLastArrival = ptsNs;
			m_bHaveArrival = true;
			m_ulNewestId = ulFrameId;
			m_bPending = true;
			return true;
		}

		// A real frame became the newest usable one. "Arrival" = the earliest point
		// at which it could be displayed: the moment its acquire fence signalled
		// (a Vulkan/Wayland host stamps it there), NOT the time the host's loop
		// noticed it and NOT the present tick that latches it -- those are quantised
		// to the refresh (+-7 ms for 60 fps on 144 Hz), the arrival is not. tNs is
		// that time. ulStreamKey identifies the source (a window, a game); another
		// key, or another size/format, is a reset.
		void OnArrival( uint64_t ulFrameId, Ns tNs, uint64_t ulStreamKey, const FrameFormat &format )
		{
			if ( m_bPts )
			{
				// Back from timestamps to arrival timing: another kind of source.
				DropHistory( Cause::Stream, true );
				m_bPts = false;
			}
			m_Est.SetMinSamples( kMinSamples );
			m_flLastIntervalMs = 0.0;
			const bool bOther = ulStreamKey != m_ulStreamKey || format != m_Format;
			if ( bOther )
				m_Mouse.Forget();         // (also after a Reset())
			if ( m_bHaveStream && bOther )
			{
				// Another source, or the same one at another size / format.
				DropHistory( Cause::Stream, true );
			}
			else if ( m_bHaveArrival && tNs > m_ulLastArrival + m_ulGapNs )
			{
				// A gap in the game's frames (a stall; the lag-spike buffer still counts it).
				NoteSpike( tNs, tNs - m_ulLastArrival );
				DropHistory( Cause::Gap, false );
			}
			else if ( m_bHaveArrival )
			{
				const Ns ulInterval = tNs >= m_ulLastArrival ? tNs - m_ulLastArrival : 0;
				NoteSpike( tNs, ulInterval );
				m_Est.AddInterval( ulInterval );
				m_Steady.AddInterval( double( ulInterval ) / double( kNsPerMs ) );
				if ( m_Est.Valid() && m_Est.IntervalMs() > kStepRatio * m_Steady.IntervalMs() )
					m_Steady.Snap( m_Est.IntervalMs() );
				m_flLastIntervalMs = ClampIntervalMs( double( ulInterval ) / double( kNsPerMs ) );
			}

			m_ulStreamKey = ulStreamKey;
			m_Format = format;
			m_bHaveStream = true;
			m_ulLastArrival = tNs;
			m_bHaveArrival = true;
			m_ulNewestId = ulFrameId;
			m_bPending = true;
			m_nArrivalsWin++;
			m_Mouse.Arrived( ulFrameId, int64_t( tNs ), m_Steady.Mature() || ( m_Steady.Valid() && m_Mouse.Gain() == 0.0 ) ? m_Steady.IntervalMs() : 0.0 );
		}

		// A paint is about to happen. `ulNewestId` is the real frame the host would
		// show for it unprocessed (the one OnArrival() last announced).
		// `bPresentTick` says whether it is a present tick that triggered it: on a
		// fixed-refresh display every paint is, and each one may consume one output
		// frame. A paint that is NOT a tick (a UI repaint) only advances when a new
		// real frame is waiting; otherwise it repeats what is being shown.
		//
		// `bSkippable`: nothing but frame generation itself asked for this paint (no
		// UI / cursor / fade repaint), so a tick that is not due a new output may
		// be dropped (Decision::skip) instead of re-presenting the cached image.
		Decision OnPaint( const Inputs &in, uint64_t ulNewestId, bool bPresentTick, bool bSkippable = false )
		{
			m_Mouse.Paint( in.mouseTurn, in.pointerCaptured, in.mouse, in.mouseCount, int64_t( in.now ),
				int64_t( in.presentNs ? in.presentNs : in.now ), in.mouseCatchUp, in.mouseAmount );

			if ( !m_bPts && ulNewestId != m_ulNewestId )
			{
				// The newest frame changed behind our back (the source switched with no
				// arrival of its own, or this is the first paint): no interval, no
				// previous frame.
				DropHistory( Cause::Stream, true );
				m_ulNewestId = ulNewestId;
				m_bPending = true;
				m_bHaveArrival = false;
			}

			const bool bFresh = m_bPending;
			m_bPending = false;

			Evaluate( in );
			if ( m_bPts && m_Plan.state == State::Pass )
			{
				// Video: a pass-through still has to SCHEDULE (the newest announced frame is
				// not the due one): real-rate planning, never inert.
				m_Plan.state = State::Generate;
				m_Plan.realRate = true;
				m_Plan.inert = false;
				m_Plan.oMs = 0.0;
			}

			Decision d;
			d.newestId = ulNewestId;
			d.showId = ulNewestId;
			d.reset = m_bNeedReset;
			if ( d.reset )
				m_bNeedReset = false;

			switch ( m_Plan.state )
			{
				case State::Pass:
					ClearPlayState();
					d.t = 1.0f;
					d.inert = m_Plan.inert;
					d.newOutput = bFresh;
					m_flDelayMs = 0.0;
					break;

				case State::Warming:
					if ( m_bPts )
					{
						PaintVideo( in, d, bPresentTick, bSkippable );
						break;
					}
					// Ask for the ring copy so the first pair after warm-up has its
					// previous frame.
					PushNewest( ulNewestId );
					d.t = 1.0f;
					d.newOutput = bFresh;
					m_flDelayMs = 0.0;
					break;

				case State::Generate:
					if ( m_bPts )
					{
						PaintVideo( in, d, bPresentTick, bSkippable );
						break;
					}
					PaintGenerated( in, d, bFresh, bPresentTick, bSkippable );
					if ( d.skip )
						m_bPending = bFresh;
					break;
			}

			d.pairTurnX = d.pairTurnY = 0.0f;
			if ( m_bPts || m_Plan.realRate )
				d.turnX = d.turnY = 0.0f;       // a repeat of an output from before
			else if ( d.prevId != 0 )
				for ( int j = 1; j < m_nHist; j++ )
					if ( m_Hist[ j - 1 ].id == d.prevId && m_Hist[ j ].id == d.currId )
						m_Mouse.PairTurn( m_Hist[ j - 1 ].arrival, m_Hist[ j ].arrival, d.pairTurnX, d.pairTurnY );
			// Raw real frames: pass-through, warm-up, real rate, video, the first frame after a cut.
			if ( m_Plan.state != State::Generate || m_Plan.realRate || m_bPts || m_nHist < 2 )
				m_Mouse.Raw();

			if ( d.newOutput )
			{
				m_nOutputs++;
				if ( d.t < 1.0f && d.prevId != 0 )
				{
					m_ulLastSynthAt = in.now;      // a generated frame (a blur window on a real frame has t = 1)
					m_bHaveSynth = true;
				}
			}
			if ( m_Plan.state == State::Generate )
			{
				m_Last = d;
				if ( m_Mouse.Active() )
					m_Last.skip = false;        // or a later repaint would inherit a held frame's skip
			}
			return d;
		}

		bool StatusDue( Ns ulNow ) const
		{
			return !m_bStatusStarted || ulNow - m_ulStatusAt >= kStatusPeriodNs;
		}

		// Resets the presented-frames window, so call it only when it is going
		// to be published.
		Report TakeStatus( const Inputs &in, Ns ulNow )
		{
			Report s;
			s.bufferTargetMs = float( m_flTargetMs );
			s.lastSpikeMs = float( m_flLagShownMs );
			s.spikesInWindow = m_nLagInWindow;
			s.outliersIgnored = m_nLagOutliers;
			s.historyFrames = m_nDepth;
			s.chosenN = in.mode == Mode::Fixed ? in.multiplier : 0;
			s.cappedAtRefresh = CapAtRefresh( in );
			s.mouseReady = m_Mouse.Ready();
			s.mouseStrength = float( m_Mouse.Strength() );
			s.mouseGain = float( m_Mouse.Gain() );
			s.mouseLagMs = float( double( m_Mouse.LagNs() ) / 1e6 );
			s.mouseMatch = float( m_Mouse.Match() );
			s.mouseTurnPx = std::hypot( m_Last.turnX, m_Last.turnY );
			s.mouseFits = m_Mouse.Fits();

			const bool bEst = m_Est.Valid();
			if ( bEst )
				s.gameFps = float( 1000.0 / m_Est.IntervalMs() );

			if ( m_bStatusStarted && ulNow > m_ulStatusAt )
				s.presentedFps = float( double( m_nOutputs ) * 1e9 / double( ulNow - m_ulStatusAt ) );
			if ( m_bStatusStarted )
			{
				if ( m_nWin == kStatusWindows )
				{
					for ( int i = 1; i < m_nWin; i++ )
						m_Win[ i - 1 ] = m_Win[ i ];
					m_nWin--;
				}
				m_Win[ m_nWin++ ] = StatusWin{ ulNow, m_nOutputs, m_nArrivalsWin };
			}
			{
				uint64_t ulOut = 0, ulArr = 0;
				for ( int i = 0; i < m_nWin; i++ )
				{
					if ( m_Win[ i ].end + kGeneratingWindowNs >= ulNow )
					{
						ulOut += m_Win[ i ].outputs;
						ulArr += m_Win[ i ].arrivals;
					}
				}
				if ( ulArr > 0 )
					s.steadyMultiplier = float( double( ulOut ) / double( ulArr ) );
			}
			m_nOutputs = 0;
			m_nArrivalsWin = 0;
			m_ulStatusAt = ulNow;
			m_bStatusStarted = true;

			if ( in.mode == Mode::Target )
			{
				const double flRefresh = std::max( in.refreshHz, 1.0 );
				s.targetFps = float( in.targetFps <= 0 ? flRefresh
					: ( s.cappedAtRefresh ? std::min( double( in.targetFps ), flRefresh ) : double( in.targetFps ) ) );
			}

			if ( !in.rendererOk )
			{
				s.reason = Reason::RendererUnavailable;
			}
			else if ( !m_bPts && m_bHaveArrival && ulNow > m_ulLastArrival + m_ulGapNs )
			{
				s.reason = Reason::GameStalled;
			}
			else if ( !bEst || m_Plan.state == State::Warming )
			{
				s.reason = ( m_Cause == Cause::Gap ) ? Reason::GameStalled : Reason::WarmingUp;
			}
			else
			{
				s.reason = ( m_bPts && m_bWaiting ) ? Reason::WaitingForDecoder : m_Plan.reason;
				if ( m_Plan.state == State::Generate )
				{
					s.delayMs = float( m_flDelayMs );
					s.bufferDelayMs = float( double( m_ulExtraNs ) / double( kNsPerMs ) );
					s.blurActive = BlurActive( in );
					s.blurWindowMs = float( m_flBlurMs );
					s.blurSamples = s.blurActive ? in.blurSamples : 0;
					if ( s.gameFps > 0.0f )
						s.effectiveMultiplier = s.presentedFps / s.gameFps;
					if ( !m_Plan.realRate )
					{
						s.fgActive = true;
						if ( s.gameFps > 0.0f )
							s.activeN = std::max( 2, int( std::lround( s.effectiveMultiplier ) ) );
						s.generating = m_bHaveSynth && ulNow >= m_ulLastSynthAt && ulNow - m_ulLastSynthAt <= kGeneratingRecentNs;
					}
				}
			}
			return s;
		}

		// --- read-only views, for tests and the host ---
		bool   EstimateValid() const { return m_Est.Valid(); }
		double IntervalMs() const { return m_Est.IntervalMs(); }
		bool   Generating() const { return m_Plan.state == State::Generate && !m_Plan.realRate; }
		// The planner is producing outputs (frame generation, or one per real frame for blur / the
		// buffer) rather than passing real frames through.
		bool   Planning() const { return m_Plan.state == State::Generate; }
		// One output per real frame (frame generation off, or the game reaches the output rate).
		bool   RealRate() const { return m_Plan.state == State::Generate && m_Plan.realRate; }
		// Real frames the host must keep addressable by id (and, with UI protection, the clean
		// copies to keep: Settings::uiHistory): kHistory, more with a delay; follows the
		// delay, see kHistoryMargin.
		int    HistoryDepth() const { return m_nDepth; }
		// Video mode: OnFrame was the last source, the pacer has room for another announced
		// frame, how many are held ahead, and whether the last paint held a frame for want of
		// the next one (Reason::WaitingForDecoder).
		bool   Timestamps() const { return m_bPts; }
		bool   WantsFrame() const { return m_nPend < kVideoLookahead; }
		int    PendingFrames() const { return m_nPend; }
		bool   WaitingForDecoder() const { return m_bPts && m_bWaiting; }
		bool   CostBlocked() const { return m_bCostBlocked; }
		// The effective output interval (after the cost guard), ms; 0 when not generating.
		double OutputMs() const { return m_Plan.state == State::Generate ? m_Plan.oMs : 0.0; }
		// The output interval is shorter than a tick and the display can show it
		// (pauseAtRefresh off): the host paints on its own timer, one tick per
		// output frame (V = that timer's target), instead of on the present-tick
		// timer. False while not generating.
		bool   ExtraTimer() const { return m_bExtra; }
		double DelayMs() const { return m_flDelayMs; }
		int    HistoryCount() const { return m_nHist; }
		// The lag-spike buffer: its live (ramped) size and its target, ms.
		double BufferMs() const { return m_flBufMs; }
		double BufferTargetMs() const { return m_flTargetMs; }
		// The content time of the last output frame (tau, ns; 0 before any).
		int64_t ContentNs() const { return m_bTauValid ? m_nTauLast : 0; }

	private:
		enum class Cause : uint8_t { Unknown, Stream, Gap, Other };
		enum class State : uint8_t { Warming, Pass, Generate };

		struct Plan
		{
			State  state = State::Warming;
			Reason reason = Reason::WarmingUp;
			bool   inert = false;   // Pass only: the renderer stays completely inert
			double oMs = 0.0;       // Generate: the effective output interval (0 in real-rate mode)
			// Generate only: one output per REAL frame, at its own time (plus the buffer's
			// delay), with the gaps between real frames filled by synths. That is the
			// planner's cadence when frame generation is off, or while the game reaches the
			// output rate (nothing to generate) and blur / the buffer still want a pair.
			bool   realRate = false;
		};

		struct HistFrame
		{
			uint64_t id = 0;
			int64_t  arrival = 0;   // ns
		};

		// Forget the previous real frames and the interval history. The
		// renderer is told through Decision::reset at the next paint.
		void DropHistory( Cause cause, bool bNewGame )
		{
			m_Est.Clear();
			m_Steady.Clear();
			m_bFlipPend = false;
			m_flLastIntervalMs = 0.0;
			ClearPlayState();
			m_Mouse.Cut();
			m_bNeedReset = true;
			m_Cause = cause;
			if ( bNewGame )
			{
				// Another game / window: its rate and its cost are unrelated to the
				// last one's.
				m_bGenInit = false;
				m_bCostBlocked = false;
				m_bProbing = false;
				ClearLag();
			}
		}

		// ---- the lag-spike buffer ----

		struct Spike
		{
			Ns     t = 0;       // arrival time of the late frame
			double ms = 0.0;    // size: interval - smoothed interval
		};

		void ClearLag()
		{
			m_nSpikes = 0;
			m_nSpikesTotal = 0;
			m_flSpikeEwma = 0.0;
			m_flBufMs = 0.0;
			m_flTargetMs = 0.0;
			m_flLowMs = 0.0;
			m_flStarveMs = 0.0;
			m_ulExtraNs = 0;
			m_ulLagLastAt = 0;
			m_flLagShownMs = 0.0;
			m_nLagInWindow = m_nLagOutliers = 0;
		}

		static double SpikeWeight( double flAgeNs, double flLookbackNs )
		{
			if ( flAgeNs > flLookbackNs )
				return 0.0;
			return kLagWeightMin + ( 1.0 - kLagWeightMin ) * 0.5 * ( 1.0 + std::cos( 3.14159265358979323846 * flAgeNs / flLookbackNs ) );
		}

		// Called for every real interval BEFORE it enters the estimator: a spike is an
		// interval above kLagSpikeRatio x the smoothed one; its size is the excess.
		void NoteSpike( Ns tNs, Ns ulIntervalNs )
		{
			if ( !m_Est.Valid() )
				return;
			const double flSmooth = m_Est.IntervalMs();
			const double flMs = double( ulIntervalNs ) / double( kNsPerMs );
			const double flSize = flMs - flSmooth;
			if ( !( flMs > kLagSpikeRatio * flSmooth ) || flSize < kLagSpikeMinMs )
				return;
			m_ulLagLastAt = tNs;
			if ( flSize <= m_flLagMaxMs )
			{
				// STALL CREDIT: the display already stood still for this stall, so the delay may
				// grow by what it was short -- at once -- and the content time resumes from where
				// it stopped instead of freezing again on the next one. A spike above the max is
				// an outlier and earns none.
				if ( flSize > m_flDelayMs )
					m_flStarveMs = std::max( m_flStarveMs, flSize - m_flDelayMs );
				m_flSpikeEwma = m_nSpikesTotal == 0 ? flSize : m_flSpikeEwma + kLagEwmaAlpha * ( flSize - m_flSpikeEwma );
				m_nSpikesTotal++;
			}
			Spike sp;
			sp.t = tNs;
			sp.ms = flSize;
			if ( m_nSpikes < kLagSpikeMax )
			{
				m_Spikes[ m_nSpikes++ ] = sp;
				return;
			}
			// Full: the entry that contributes least right now (smallest size x weight) goes.
			int nWorst = 0;
			double flWorst = 1e300;
			for ( int i = 0; i < m_nSpikes; i++ )
			{
				const double flAge = tNs > m_Spikes[ i ].t ? double( tNs - m_Spikes[ i ].t ) : 0.0;
				const double flV = m_Spikes[ i ].ms * SpikeWeight( flAge, m_flLagLookbackNs );
				if ( flV < flWorst )
				{
					flWorst = flV;
					nWorst = i;
				}
			}
			m_Spikes[ nWorst ] = sp;
		}

		// The buffer's target for the settings, ms (also fills the window counters).
		double LagTargetMs( const Inputs &in, double flIntervalMs, Ns ulNow )
		{
			const LagBufferSettings &lb = in.lagBuffer;
			// What kHistoryMax frames can hold at this game rate.
			const double flCap = std::min( m_flLagMaxMs, double( kHistoryMax - kHistory - kHistoryMargin ) * flIntervalMs );
			m_nLagInWindow = m_nLagOutliers = 0;
			double flBase = 0.0;
			m_flLagShownMs = 0.0;
			int n = 0;
			for ( int i = 0; i < m_nSpikes; i++ )
			{
				const double flAge = ulNow > m_Spikes[ i ].t ? double( ulNow - m_Spikes[ i ].t ) : 0.0;
				if ( flAge > m_flLagLookbackNs )
					continue;                                  // expired
				m_Spikes[ n++ ] = m_Spikes[ i ];
				if ( m_Spikes[ i ].t == m_ulLagLastAt )
					m_flLagShownMs = m_Spikes[ i ].ms;
				if ( m_Spikes[ i ].ms > m_flLagMaxMs )
				{
					m_nLagOutliers++;                          // an outlier: never sized for
					continue;
				}
				m_nLagInWindow++;
				flBase = std::max( flBase, m_Spikes[ i ].ms * SpikeWeight( flAge, m_flLagLookbackNs ) );
			}
			m_nSpikes = n;
			if ( m_nLagInWindow >= 1 && m_nSpikesTotal >= 2 )
				flBase = std::max( flBase, kLagFloorFrac * m_flSpikeEwma );
			if ( lb.testMode == LagTestMode::ForceMax )
				return flCap;
			if ( lb.testMode == LagTestMode::ForceMin )
				return 0.0;
			return flBase > 0.0 ? std::min( flBase * ( 1.0 + kLagMarginFrac ) + kLagMarginMs, flCap ) : 0.0;
		}

		// Once per paint, before the plan: sizes the target, ramps D_buf toward it.
		void UpdateBuffer( const Inputs &in, int64_t V )
		{
			double flDtMs = 0.0;
			if ( m_bRampV && V > m_nRampV )
				flDtMs = std::min( double( V - m_nRampV ) / 1e6, kLagRampMaxDtMs );
			m_nRampV = V;
			m_bRampV = true;
			m_flDtMs = flDtMs;

			const LagBufferSettings &lb = in.lagBuffer;
			// Switched off: drop the buffer at once (one forward step of tau; tau stays
			// monotonic). Why: the user: "turning it off should immediately remove the buffer".
			if ( !lb.enabled )
			{
				// A paint that repeats the last output (cadence) does not recompute D, so
				// take the buffer off the reported delay now too.
				m_flDelayMs = std::max( 0.0, m_flDelayMs - m_flBufMs );
				m_flBufMs = 0.0;
				m_flLowMs = 0.0;
				m_flStarveMs = 0.0;
				m_flTargetMs = 0.0;
				m_ulGapNs = kGapResetNs;
				m_ulExtraNs = in.extraDelayNs;
				return;
			}
			auto Fin = []( double v, double lo, double hi ) { return v != v ? lo : std::min( std::max( v, lo ), hi ); };
			m_flLagMaxMs = Fin( lb.maxBufferMs, 0.0, kLagMaxBufferMs );
			m_flLagLookbackNs = Fin( lb.lookbackSec, 1.0, kLagMaxLookbackSec ) * 1e9;
			// A stall must not reset the pipeline before a spike the buffer is sized for.
			m_ulGapNs = lb.enabled ? std::max( kGapResetNs, Ns( m_flLagMaxMs * 1e6 ) + 50 * kNsPerMs ) : kGapResetNs;

			// No measured game interval yet (a cold start, or just after a stream change): the
			// cap (kHistoryMax frames at this rate), the history depth and the content timing
			// all need one, so hold the buffer where it is instead of sizing it from a guess.
			// Why: a ForceMax buffer was sized against the (then) 4 ms interval clamp and asked for
			// ~27 frames for the first paints (the depth then took two shrink dwells to settle).
			if ( !m_Est.Valid() )
			{
				m_flTargetMs = m_flBufMs;
				m_flLowMs = 0.0;
				m_ulExtraNs = in.extraDelayNs + Ns( m_flBufMs * 1e6 );
				return;
			}
			const double flInterval = m_Est.IntervalMs();
			m_flTargetMs = lb.enabled ? LagTargetMs( in, flInterval, in.now ) : 0.0;

			const double flStep = kLagRampEps * flDtMs;
			if ( m_flTargetMs > m_flBufMs )
			{
				// Growth is the ramp's step, plus the stall credit when a spike just starved the
				// display (NoteSpike), never past the target (which the history cap bounds).
				m_flBufMs = std::min( m_flBufMs + flStep + m_flStarveMs, m_flTargetMs );
				m_flLowMs = 0.0;
			}
			else if ( m_flBufMs > m_flTargetMs )
			{
				const bool bNow = !lb.enabled || lb.testMode != LagTestMode::Off;
				const bool bBelow = m_flTargetMs <= 0.0 ? m_flBufMs > 0.0 : m_flBufMs > m_flTargetMs + kLagShrinkBandMs;
				if ( bNow )
				{
					m_flBufMs = std::max( m_flBufMs - flStep, m_flTargetMs );
				}
				else if ( bBelow )
				{
					m_flLowMs += flDtMs;
					if ( m_flLowMs >= kLagShrinkDwellMs )
					{
						const double flGoal = m_flTargetMs > 0.0 ? m_flTargetMs + 0.5 * kLagShrinkBandMs : 0.0;
						m_flBufMs = std::max( m_flBufMs - flStep, flGoal );
					}
				}
				else
				{
					m_flLowMs = 0.0;
				}
			}
			else
			{
				m_flLowMs = 0.0;
			}
			m_flStarveMs = 0.0;
			m_ulExtraNs = in.extraDelayNs + Ns( m_flBufMs * 1e6 );
		}

		// Real frames to keep: kHistory with no delay, else what the delay reaches back (see
		// kHistoryMargin). Grows at once and AHEAD of the ramp (it counts the target), shrinks
		// after kDepthShrinkDwellMs and only past frames the content time has left.
		void UpdateDepth( const Inputs &in )
		{
			// Never size the depth from the buffer delay before the interval is measured
			// (dividing by the interval clamp balloons it); keep what it is (kHistory at start).
			if ( !m_Est.Valid() )
				return;
			const double flInterval = std::max( m_Est.IntervalMs(), kMinIntervalMs );
			const double flExtraMs = double( in.extraDelayNs ) / 1e6 + std::max( m_flBufMs, m_flTargetMs );
			int nWant = kHistory;
			if ( flExtraMs > 0.0 )
			{
				const double flBaseMs = ( m_Plan.state == State::Generate && !m_Plan.realRate ) ? DelayBaseFor( in ) : 0.0;
				nWant = std::min( kHistoryMax, std::max( kHistory, int( std::ceil( ( flBaseMs + flExtraMs ) / flInterval - 1e-9 ) ) + kHistoryMargin ) );
			}
			if ( nWant >= m_nDepth )
			{
				m_nDepth = nWant;
				m_flDepthLowMs = 0.0;
				return;
			}
			m_flDepthLowMs += m_flDtMs;
			if ( m_flDepthLowMs < kDepthShrinkDwellMs )
				return;
			if ( m_nHist > nWant && m_bTauValid && m_Hist[ m_nHist - nWant ].arrival > m_nTauLast )
				return;     // the content time is still inside the frames that would go
			m_nDepth = nWant;
			m_flDepthLowMs = 0.0;
		}

		// Everything about the output sequence in progress (the content time, the
		// cadence phase, the frames kept).
		void ClearPlayState()
		{
			m_nHist = 0;
			m_bTauValid = false;
			m_nNextDue = 0;
			m_bExpectPaint = false;
			m_bHavePair = false;
			m_nPairSynths = 0;
			m_flBlurMs = 0.0;
			m_Last = Decision();
			m_nPend = 0;
			m_bWaiting = false;
		}

		void PushNewest( uint64_t ulId )
		{
			if ( m_nHist > 0 && m_Hist[ m_nHist - 1 ].id == ulId )
				return;
			while ( m_nHist >= m_nDepth )
			{
				for ( int i = 1; i < m_nHist; i++ )
					m_Hist[ i - 1 ] = m_Hist[ i ];
				m_nHist--;
			}
			m_Hist[ m_nHist++ ] = HistFrame{ ulId, int64_t( m_ulLastArrival ) };
		}

		// Chooses what this paint does in general: pass-through (and why), warm-up,
		// or generation (and at what output interval).
		void Evaluate( const Inputs &in )
		{
			const bool bCap = CapAtRefresh( in );
			const uint32_t uKey = uint32_t( in.mode ) | ( uint32_t( in.multiplier ) << 2 ) |
				( uint32_t( in.targetFps ) << 8 ) | ( uint32_t( in.priority ) << 24 ) | ( uint32_t( bCap ) << 25 ) |
				( uint32_t( in.frameGen ) << 26 );
			if ( uKey != m_uCfgKey )
			{
				// The user picked something else: forget the content time and the
				// hysteresis memory and adopt the new target at once.
				m_uCfgKey = uKey;
				m_bGenInit = false;
				m_bFlipPend = false;
				m_bTauValid = false;
				m_nNextDue = 0;
				m_bExpectPaint = false;
				m_Last = Decision();
			}

			Plan p;
			m_bExtra = false;
			if ( m_bPts )
			{
				// Video: no arrival spikes to size a buffer for and D is 0 on the media clock.
				m_flBufMs = m_flTargetMs = 0.0;
				m_ulExtraNs = 0;
				m_nDepth = kHistory;
				m_flDtMs = 0.0;
			}
			else
			{
				UpdateBuffer( in, int64_t( in.presentNs ? in.presentNs : in.now ) );
				UpdateDepth( in );
			}
			const bool bFG = in.frameGen;
			const bool bBlur = BlurActive( in );
			const bool bDelay = m_ulExtraNs > 0;
			if ( !bFG && !bBlur && !bDelay )
			{
				// Frame generation off and nothing else asked for a pair: not a feature, a
				// pass-through. The host may also simply not call the pacer.
				p.state = State::Pass;
				p.reason = Reason::Off;
				p.inert = true;
				m_Plan = p;
				return;
			}
			if ( !in.rendererOk )
			{
				// Keep telling the renderer (not inert): it only re-checks whether it
				// can run when it is driven, and it would otherwise stay "unavailable"
				// forever after the cause (HDR, ...) went away.
				p.state = State::Pass;
				p.reason = Reason::RendererUnavailable;
				p.inert = false;
				m_Plan = p;
				return;
			}
			if ( !m_Est.Valid() )
			{
				p.state = State::Warming;
				p.reason = Reason::WarmingUp;
				m_Plan = p;
				return;
			}

			const double flInterval = m_Est.IntervalMs();
			const double flBaseMs = OutputIntervalMs( in.mode, in.multiplier, in.targetFps, flInterval, in.refreshHz, bCap );

			// The game reaches the output rate: nothing to generate. Judged on the STEADY rate
			// (video: the exact PTS interval), as a ratio band (kStopRatio / kStartRatio) that must
			// also HOLD for a dwell before the state changes (kStopDwellMs / kStartDwellMs; video:
			// none). The first decision after a start or a change uses the stop ratio alone,
			// re-taken at every paint until the steady rate is mature (SteadyRate::Mature).
			const double flSteadyMs = m_bPts ? flInterval : m_Steady.IntervalMs();
			const double flRatio = OutputRatio( flSteadyMs,
				OutputIntervalMs( in.mode, in.multiplier, in.targetFps, flSteadyMs, in.refreshHz, bCap ) );
			const bool bWantFlip = m_bGen ? flRatio < kStopRatio : flRatio > kStartRatio;
			if ( !m_bGenInit )
			{
				// Follows the stop ratio at once, but is only COMMITTED (the band and the dwell
				// take over) once the steady rate is mature: the first few intervals' median is
				// 6% noisy, and a game at 262 fps whose young estimate read "reaches the target"
				// stayed passed through for good (76 of 300 sessions started that way).
				m_bGen = flRatio > kStopRatio;
				m_bGenInit = m_bPts || m_Steady.Mature();
				m_bFlipPend = false;
			}
			else if ( !bWantFlip )
			{
				m_bFlipPend = false;
			}
			else if ( m_bPts )
			{
				m_bGen = !m_bGen;
			}
			else
			{
				if ( !m_bFlipPend )
				{
					m_bFlipPend = true;
					m_ulFlipSince = in.now;
				}
				const Ns ulDwell = Ns( ( m_bGen ? kStopDwellMs : kStartDwellMs ) * 1e6 );
				if ( in.now >= m_ulFlipSince + ulDwell || ( !m_bGen && flRatio >= kDecisiveStartRatio ) )
				{
					m_bGen = !m_bGen;
					m_bFlipPend = false;
				}
			}
			// Real-rate: no generated frames (off, or the game reaches the output rate),
			// but blur and / or the buffer still want a pair for every real frame.
			const bool bRealRate = !bFG || !m_bGen;
			if ( bRealRate && !bBlur && !bDelay )
			{
				p.state = State::Pass;
				p.reason = Reason::GameTooFast;
				p.inert = true;
				m_Plan = p;
				return;
			}
			// What one output costs, in synths: blur averages blurSamples of them.
			const float flSynthMs = ( in.synthMs >= 0.0f && bBlur ) ? in.synthMs * float( std::max( in.blurSamples, 1 ) ) : in.synthMs;

			double flOutMs = flBaseMs;
			Reason eReason = Reason::Normal;

			const bool bTimed = in.estimateMs >= 0.0f && in.synthMs >= 0.0f;
			if ( !bTimed || !in.costGuard )
			{
				m_bCostBlocked = false;
				m_bProbing = false;
			}
			else
			{
				if ( m_bCostBlocked && !m_bProbing && in.now >= m_ulCostBlockedAt + kCostProbeNs )
				{
					m_bProbing = true;
					m_ulProbeStart = in.now;
					m_uProbeSeq = in.costSeq;
				}
				if ( m_bProbing )
				{
					if ( in.costSeq != m_uProbeSeq )
					{
						// A measurement of a pair generated by the probe.
						m_bProbing = false;
						if ( MaxSynthsPerPair( flInterval, in.estimateMs, flSynthMs ) >= 1 )
							m_bCostBlocked = false;
						else
							m_ulCostBlockedAt = in.now;
					}
					else if ( in.now >= m_ulProbeStart + kCostProbeMaxNs )
					{
						// Nothing measured: stay blocked, try again later.
						m_bProbing = false;
						m_ulCostBlockedAt = in.now;
					}
				}

				if ( m_bCostBlocked )
				{
					if ( !m_bProbing )
					{
						p.state = State::Pass;
						p.reason = Reason::CostGuard;
						p.inert = true;
						m_Plan = p;
						return;
					}
					// The probe: one generated frame per real frame.
					flOutMs = std::max( flOutMs, flInterval * 0.5 );
					eReason = Reason::CostGuard;
				}
				else
				{
					const int nMax = MaxSynthsPerPair( flInterval, in.estimateMs, flSynthMs );
					if ( nMax < 1 )
					{
						m_bCostBlocked = true;
						m_ulCostBlockedAt = in.now;
						p.state = State::Pass;
						p.reason = Reason::CostGuard;
						p.inert = true;
						m_Plan = p;
						return;
					}
					const double flCostMs = flInterval / double( nMax + 1 );
					if ( !bRealRate && flCostMs > flOutMs + 1e-9 )
					{
						flOutMs = flCostMs;
						eReason = Reason::CostGuard;
					}
				}
			}

			p.state = State::Generate;
			p.reason = eReason != Reason::Normal ? eReason : ( !bRealRate ? Reason::Normal : ( bFG ? Reason::GameTooFast : Reason::Off ) );
			p.oMs = bRealRate ? 0.0 : flOutMs;
			p.realRate = bRealRate;
			m_Plan = p;

			// Beyond the refresh: only when the cap is off, with a band so an output
			// interval hovering at one tick does not flap between the two timers.
			if ( !bCap && !bRealRate )
			{
				const double flTickMs = 1000.0 / std::max( in.refreshHz, 1.0 );
				m_bExtra = m_bExtraPrev ? flOutMs < flTickMs * kExtraLeave : flOutMs < flTickMs * kExtraEnter;
			}
			m_bExtraPrev = m_bExtra;
		}

		static bool BlurActive( const Inputs &in )
		{
			return in.blur && in.blurAmount > 0.0 && in.blurSamples >= 2;
		}

		// The delay D for the current plan, ms: the base delay (Low latency /
		// Smoothness while generating, 0 in real-rate) plus the buffer's.
		double DelayFor( const Inputs &in ) const
		{
			const double flExtraMs = double( m_ulExtraNs ) / double( kNsPerMs );
			if ( m_Plan.realRate )
				return flExtraMs;
			return DelayBaseFor( in ) + flExtraMs;
		}

		double DelayBaseFor( const Inputs &in ) const
		{
			const double flInterval = m_Est.IntervalMs();
			if ( in.priority == Priority::Smoothness )
				return SmoothnessDelayMs( flInterval, m_Est.SpreadMs() );
			const double flI = LowLatencyIntervalMs( flInterval, m_flLastIntervalMs );
			const double flBase = LowLatencyDelayMs( flI, m_Plan.oMs );
			// i - o plus the typical jitter. No floor of one o and no paint lead: minimal
			// delay is the point (see LowLatencyMarginMs). Zero stays zero (game at the output rate).
			return flBase > 0.0 ? flBase + LowLatencyMarginMs( m_Est.JitterP75Ms(), flI ) : 0.0;
		}

		void Repeat( Decision &d, const Decision &last, bool bRepaintNext ) const
		{
			const bool bReset = d.reset;
			const uint64_t ulNewest = d.newestId;
			d = last;
			d.newestId = ulNewest;
			if ( !m_Plan.realRate || last.showId == 0 )
				d.showId = ulNewest;
			d.reset = bReset;
			d.newOutput = false;
			d.repaintNext = bRepaintNext;
		}

		void PaintGenerated( const Inputs &in, Decision &d, bool bFresh, bool bPresentTick, bool bSkippable )
		{
			// A cadence-skip tick, decided before anything is consumed.
			if ( bSkippable && bPresentTick && !d.reset && m_nHist >= 2 && m_nNextDue != 0 && m_Last.t < 1.0f && m_Last.outId != 0 )
			{
				const double flTickMs = 1000.0 / std::max( in.refreshHz, 1.0 );
				const int64_t V = int64_t( in.presentNs ? in.presentNs : in.now );
				if ( m_Plan.oMs > flTickMs * 1.02 && V + int64_t( flTickMs * 1e6 ) / 2 < m_nNextDue )
				{
					Repeat( d, m_Last, true );
					d.skip = true;
					return;
				}
			}

			PushNewest( d.newestId );

			if ( m_nHist < 2 )
			{
				// First frame after a reset / a pass-through: it is only copied;
				// generation starts with the next one.
				d.t = 1.0f;
				d.newOutput = bFresh;
				m_flDelayMs = 0.0;
				return;
			}

			if ( m_Plan.realRate )
			{
				PaintRealRate( in, d, bFresh, bPresentTick, bSkippable );
				return;
			}

			const bool bExpect = bFresh || m_bExpectPaint;
			if ( !bExpect || ( !bPresentTick && !bFresh ) )
			{
				// Nothing new to show (a UI / cursor repaint): the same output again.
				Repeat( d, m_Last, m_bExpectPaint );
				return;
			}

			const int64_t V = int64_t( in.presentNs ? in.presentNs : in.now );
			const double flTickMs = 1000.0 / std::max( in.refreshHz, 1.0 );
			const double flOutMs = m_Plan.oMs;
			const bool bCadence = flOutMs > flTickMs * 1.02;

			// Output cadence: a tick that does not cross the output interval keeps
			// the previous image. A real frame held (t = 1) is not repeatable once
			// the host has moved on, so only a cached synth may be skipped over.
			const bool bLastSynth = m_Last.t < 1.0f && m_Last.outId != 0;
			const int64_t nDueBefore = m_nNextDue;
			if ( bCadence )
			{
				const int64_t nTickNs = int64_t( flTickMs * 1e6 );
				const int64_t nOutNs = int64_t( flOutMs * 1e6 );
				const bool bDue = m_nNextDue != 0 && V + nTickNs / 2 >= m_nNextDue;
				if ( m_nNextDue != 0 && !bDue && bLastSynth )
				{
					Repeat( d, m_Last, true );
					return;
				}
				// A due tick advances the accumulator by one output interval, but
				// never lets it lag more than one tick behind (slots that lapsed
				// while holding a real frame are not made up for with a burst). An
				// output that was not due (a new real frame after a held one) starts
				// the phase afresh.
				if ( bDue )
					m_nNextDue = std::max( m_nNextDue + nOutNs, V + nOutNs - nTickNs );
				else
					m_nNextDue = V + nOutNs;
			}
			else
			{
				m_nNextDue = 0;
			}

			// Content time: tau = V - D, never older than the last output's.
			const double flDelayMs = DelayFor( in );
			m_flDelayMs = flDelayMs;
			int64_t tau = V - int64_t( flDelayMs * 1e6 );
			if ( m_bTauValid && tau < m_nTauLast )
				tau = m_nTauLast;
			m_nTauLast = tau;
			m_bTauValid = true;

			const HistFrame &newest = m_Hist[ m_nHist - 1 ];
			d.newOutput = true;

			// Low latency plays only the newest pair (a new real frame snaps the
			// content time to it); Smoothness may still be inside an older one.
			// With the buffer's delay older pairs are played too: that delay is the point.
			const int jMin = ( in.priority == Priority::LowLatency && m_ulExtraNs == 0 ) ? m_nHist - 2 : 0;
			bool bReal = tau >= newest.arrival;
			int j = m_nHist - 2;
			double t = 1.0;
			if ( !bReal )
			{
				while ( j > jMin && m_Hist[ j ].arrival > tau )
					j--;
				const int64_t nSpan = std::max<int64_t>( m_Hist[ j + 1 ].arrival - m_Hist[ j ].arrival, 1 );
				t = double( tau - m_Hist[ j ].arrival ) / double( nSpan );
				if ( j + 1 == m_nHist - 1 && t >= kRealSnapT )
					bReal = true;
				else
					t = std::min( std::max( t, kTMin ), kRealSnapT );
			}

			// The mouse turn. A real frame that would need one is shown as a synth just before
			// it, turned; one that needs none stays, but the painting goes on so that the next
			// mouse motion is seen.
			const bool bTurn = m_Mouse.Active();
			if ( bReal && bTurn )
			{
				m_Mouse.Turn( m_Hist[ m_nHist - 2 ].arrival, newest.arrival, 1.0, d.turnX, d.turnY );
				if ( std::hypot( d.turnX, d.turnY ) >= kMouseShowPx )
				{
					bReal = false;
					j = m_nHist - 2;
					t = kRealSnapT;
				}
				else if ( m_Last.outId != 0 && m_Last.t == 1.0f && m_Last.showId == newest.id && m_Last.turnX == 0.0f && m_Last.turnY == 0.0f )
				{
					// The same real frame again: not a new output, and no cadence slot used.
					Repeat( d, m_Last, true );
					d.skip = bSkippable && bPresentTick && !bFresh;
					m_nNextDue = nDueBefore;
					m_bExpectPaint = true;
					return;
				}
				else
				{
					d.turnX = d.turnY = 0.0f;
				}
			}

			if ( bReal )
			{
				// The real frame itself: nothing more is due until a newer one arrives.
				FinishReal( in, d, m_nHist - 1 );
				d.repaintNext = bTurn;
				m_bExpectPaint = bTurn;
				m_bHavePair = false;
				return;
			}
			if ( bTurn )
				m_Mouse.Turn( m_Hist[ j ].arrival, m_Hist[ j + 1 ].arrival, t, d.turnX, d.turnY );

			FinishSynth( in, d, j, t, bLastSynth );
			d.repaintNext = true;
			m_bExpectPaint = true;
		}

		// ---- video mode: one output per tick at the PTS that belongs to the tick ----

		void PaintVideo( const Inputs &in, Decision &d, bool bPresentTick, bool bSkippable )
		{
			const int64_t V = int64_t( in.presentNs ? in.presentNs : in.now );
			const double flRate = ( in.playbackRate > 0.0 && std::isfinite( in.playbackRate ) ) ? in.playbackRate : 1.0;
			const int64_t tau = int64_t( std::llround( double( V - in.mediaOffsetNs ) * flRate ) );
			m_flDelayMs = 0.0;
			const bool bSynth = m_Plan.state == State::Generate && !m_Plan.realRate;
			const bool bHaveLast = m_Last.outId != 0;

			auto RepeatLast = [&]( bool bSkip )
			{
				const bool bReset = d.reset;
				const uint64_t ulNewest = d.newestId;
				d = m_Last;
				d.newestId = ulNewest;
				d.reset = bReset;
				d.newOutput = false;
				d.repaintNext = true;
				d.skip = bSkip;
			};

			d.newestId = m_nHist > 0 ? m_Hist[ m_nHist - 1 ].id : 0;
			d.showId = d.newestId;
			d.t = d.t0 = d.t1 = 1.0f;
			if ( !bPresentTick && bHaveLast )
			{
				RepeatLast( false );    // a UI repaint between ticks: nothing new is due
				return;
			}

			// The output cadence (Fixed N / Target below the refresh): a tick that does not
			// cross the output interval keeps the previous image.
			const double flTickMs = 1000.0 / std::max( in.refreshHz, 1.0 );
			const bool bCadence = bSynth && m_Plan.oMs > flTickMs * 1.02;
			if ( bCadence )
			{
				const int64_t nTickNs = int64_t( flTickMs * 1e6 );
				const int64_t nOutNs = int64_t( m_Plan.oMs * 1e6 );
				const bool bDue = m_nNextDue != 0 && V + nTickNs / 2 >= m_nNextDue;
				if ( m_nNextDue != 0 && !bDue && bHaveLast )
				{
					RepeatLast( bSkippable );
					return;
				}
				m_nNextDue = bDue ? std::max( m_nNextDue + nOutNs, V + nOutNs - nTickNs ) : V + nOutNs;
			}
			else
			{
				m_nNextDue = 0;
			}

			// Promote announced frames until the newest known one is past tau (the upper end
			// of the pair that brackets it), or none is left.
			while ( m_nPend > 0 && ( m_nHist == 0 || m_Hist[ m_nHist - 1 ].arrival <= tau ) )
			{
				while ( m_nHist >= m_nDepth )
				{
					for ( int i = 1; i < m_nHist; i++ )
						m_Hist[ i - 1 ] = m_Hist[ i ];
					m_nHist--;
				}
				m_Hist[ m_nHist++ ] = m_Pend[ 0 ];
				for ( int i = 1; i < m_nPend; i++ )
					m_Pend[ i - 1 ] = m_Pend[ i ];
				m_nPend--;
			}
			d.newestId = m_nHist > 0 ? m_Hist[ m_nHist - 1 ].id : 0;
			d.showId = d.newestId;
			if ( m_nHist == 0 )
			{
				m_bWaiting = false;
				return;                 // nothing announced yet
			}

			int j = m_nHist - 1;        // the last frame whose time has come
			while ( j >= 0 && m_Hist[ j ].arrival > tau )
				j--;
			const bool bHaveNext = j >= 0 && j + 1 < m_nHist;
			// A frame whose time has come with none after it: the decoder is late (or the
			// stream ended): hold it, never extrapolate.
			m_bWaiting = j == m_nHist - 1 && tau > m_Hist[ j ].arrival;

			int jReal = std::max( j, 0 );          // before the first frame: show the first
			double t = 1.0;
			bool bReal = true;
			if ( bHaveNext )
			{
				// Within kPtsSnap of a frame's time is that frame (a tick time is rounded to
				// whole ns; the frame itself is not a tick late for it, and no synth that
				// close is worth making).
				const double flSpan = double( std::max<int64_t>( m_Hist[ j + 1 ].arrival - m_Hist[ j ].arrival, 1 ) );
				t = double( tau - m_Hist[ j ].arrival ) / flSpan;
				if ( t >= 1.0 - kPtsSnap )
					jReal = j + 1;
				else if ( t > kPtsSnap && bSynth )
					bReal = false;
			}

			m_nTauLast = tau;
			m_bTauValid = true;
			if ( bReal )
			{
				if ( bHaveLast && m_Last.prevId == 0 && m_Last.t0 == 1.0f && m_Last.showId == m_Hist[ jReal ].id && !BlurActive( in ) )
				{
					// the same real frame again: nothing new to present, and skippable when the
					// ring has nothing new to copy either (the newest announced frame is unchanged)
					RepeatLast( bSkippable && d.newestId == m_Last.newestId );
					return;
				}
				d.newOutput = true;
				FinishReal( in, d, jReal );
			}
			else
			{
				d.newOutput = true;
				FinishSynth( in, d, j, t, m_Last.t < 1.0f && bHaveLast );
			}
			d.repaintNext = true;
		}

		// ---- the shared end of every output: which pair, which window, which image ----

		// The output interval ShownFrame blur is measured in, ns.
		double BlurOutputNs() const
		{
			return ( m_Plan.realRate ? m_Est.IntervalMs() : m_Plan.oMs ) * 1e6;
		}

		// A real frame hist[jShown] is the output. With blur its window is cut from the
		// pair (jShown - 1, jShown), ending at the frame itself.
		void FinishReal( const Inputs &in, Decision &d, int jShown )
		{
			d.t = d.t0 = d.t1 = 1.0f;
			d.prevId = d.currId = 0;
			d.showId = m_Hist[ jShown ].id;
			d.outId = ++m_ulOutSeq;
			m_flBlurMs = 0.0;
			if ( BlurActive( in ) && jShown >= 1 )
			{
				const double flSpan = double( m_Hist[ jShown ].arrival - m_Hist[ jShown - 1 ].arrival );
				const BlurSpan w = BlurWindow( 1.0, BlurOutputNs(), flSpan, in.blurAmount, in.blurRelative );
				if ( w.t0 < w.t1 )
				{
					d.prevId = m_Hist[ jShown - 1 ].id;
					d.currId = m_Hist[ jShown ].id;
					d.t0 = w.t0;
					d.t1 = w.t1;
					m_flBlurMs = double( w.t1 - w.t0 ) * flSpan / 1e6;
				}
			}
		}

		// A synth at t between hist[j] and hist[j + 1], with its blur window.
		void FinishSynth( const Inputs &in, Decision &d, int j, double t, bool bLastSynth )
		{
			d.prevId = m_Hist[ j ].id;
			d.currId = m_Hist[ j + 1 ].id;
			d.t = float( t );

			if ( m_bHavePair && m_PairPrev == d.prevId && m_PairCurr == d.currId )
			{
				m_nPairSynths++;
			}
			else
			{
				m_bHavePair = true;
				m_PairPrev = d.prevId;
				m_PairCurr = d.currId;
				m_nPairSynths = 1;
			}

			// The same instant of the same pair with the same turn needs no second synth (a
			// clamped content time), and a pair at its synth cap repeats its last one, unless
			// the turn has changed: the cap must not freeze the view while the mouse moves.
			const bool bSamePair = bLastSynth && m_Last.prevId == d.prevId && m_Last.currId == d.currId;
			const bool bSameTurn = std::hypot( m_Last.turnX - d.turnX, m_Last.turnY - d.turnY ) < kMouseSamePx;
			if ( bSamePair && bSameTurn && ( m_nPairSynths > kMaxSynthsPerPair || std::fabs( m_Last.t - d.t ) < 1e-4f ) )
			{
				d.turnX = m_Last.turnX;
				d.turnY = m_Last.turnY;
				d.t = m_Last.t;
				d.outId = m_Last.outId;
				m_nPairSynths = std::min( m_nPairSynths, kMaxSynthsPerPair );
			}
			else
			{
				d.outId = ++m_ulOutSeq;
			}

			d.t0 = d.t1 = d.t;
			m_flBlurMs = 0.0;
			if ( BlurActive( in ) )
			{
				const double flSpan = double( m_Hist[ j + 1 ].arrival - m_Hist[ j ].arrival );
				const BlurSpan w = BlurWindow( d.t, BlurOutputNs(), flSpan, in.blurAmount, in.blurRelative );
				d.t0 = w.t0;
				d.t1 = w.t1;
				m_flBlurMs = double( w.t1 - w.t0 ) * flSpan / 1e6;
			}
		}

		// REAL-RATE CADENCE: one output per real frame, at that frame's own time plus
		// the buffer's delay D (the frame whose time has come: the newest one with
		// arrival <= tau = V - D), and a gap between real frames -- a lag spike the
		// delay covers -- is filled by synths at one smoothed game interval spacing from
		// the last output, between the pair that brackets that instant. Without a
		// delay nothing is ever bracketed (every real frame is already due the moment it
		// exists), so the result is exactly one real frame per real frame. A real frame
		// that arrives within the snap tolerance max(2 ms, 15%) after a planned fill
		// instant is waited for (shown as itself) instead of being filled before.
		void PaintRealRate( const Inputs &in, Decision &d, bool bFresh, bool bPresentTick, bool bSkippable )
		{
			if ( !bPresentTick && !bFresh )
			{
				// Nothing new to show (a UI / cursor repaint): the same output again.
				Repeat( d, m_Last, m_bExpectPaint );
				return;
			}

			const int64_t V = int64_t( in.presentNs ? in.presentNs : in.now );
			const double flDelayMs = DelayFor( in );
			m_flDelayMs = flDelayMs;
			const int64_t tauNow = V - int64_t( flDelayMs * 1e6 );
			const double flIntervalMs = m_Est.IntervalMs();
			const int64_t nIntervalNs = int64_t( flIntervalMs * 1e6 );

			int jDue = -1;
			for ( int k = m_nHist - 1; k >= 0; k-- )
			{
				if ( m_Hist[ k ].arrival <= tauNow )
				{
					jDue = k;
					break;
				}
			}

			bool bOut = false;
			bool bReal = false;
			int j = 0;
			double t = 1.0;
			int64_t tau = 0;
			if ( jDue >= 0 && ( !m_bTauValid || m_Hist[ jDue ].arrival > m_nTauLast ) )
			{
				bOut = bReal = true;
				j = jDue;
				tau = m_Hist[ jDue ].arrival;
			}
			else if ( m_bTauValid )
			{
				// Past the planned instant of the next output and no real frame is due:
				// fill, if a later real frame is already known to bracket it.
				const int64_t tauPlan = std::max( m_nTauLast + nIntervalNs, tauNow - nIntervalNs );
				if ( tauNow >= tauPlan )
				{
					for ( int k = m_nHist - 2; k >= 0; k-- )
					{
						if ( m_Hist[ k ].arrival <= tauPlan && tauPlan < m_Hist[ k + 1 ].arrival )
						{
							const int64_t nTol = int64_t( std::max( 2.0, 0.15 * flIntervalMs ) * 1e6 );
							if ( m_Hist[ k + 1 ].arrival - tauPlan > nTol )
							{
								const int64_t nSpan = std::max<int64_t>( m_Hist[ k + 1 ].arrival - m_Hist[ k ].arrival, 1 );
								t = std::min( std::max( double( tauPlan - m_Hist[ k ].arrival ) / double( nSpan ), kTMin ), kRealSnapT );
								bOut = true;
								j = k;
								tau = tauPlan;
							}
							break;
						}
					}
				}
			}

			// Something known is still to be shown (its own time, or a fill before it):
			// ask for the next tick. Nothing known, nothing to wait for: the next
			// arrival wakes the host.
			const bool bPending = m_Hist[ m_nHist - 1 ].arrival > ( bOut ? tau : ( m_bTauValid ? m_nTauLast : INT64_MIN ) );

			if ( !bOut )
			{
				Repeat( d, m_Last, bPending );
				m_bExpectPaint = bPending;
				// Nothing new to show and no new real frame to ingest (its ring copy is
				// the paint a fresh frame needs even when it is not shown yet): a
				// present tick with nothing but a held frame is not worth compositing.
				d.skip = bSkippable && bPresentTick && !bFresh && !d.reset && m_Last.outId != 0;
				return;
			}

			m_nTauLast = tau;
			m_bTauValid = true;
			d.newOutput = true;
			if ( bReal )
			{
				FinishReal( in, d, j );
				m_bHavePair = false;
			}
			else
			{
				FinishSynth( in, d, j, t, m_Last.t < 1.0f && m_Last.outId != 0 );
			}
			d.repaintNext = bPending;
			m_bExpectPaint = bPending;
		}

		// -- arrivals / geometry --
		uint64_t m_ulNewestId = 0;
		bool     m_bPending = false;         // the newest arrival has not been painted yet
		bool     m_bHaveArrival = false;
		Ns       m_ulLastArrival = 0;
		double   m_flLastIntervalMs = 0.0;   // the most recent real interval (0 = none yet)
		bool     m_bHaveStream = false;
		uint64_t m_ulStreamKey = 0;
		FrameFormat m_Format;
		IntervalEstimator m_Est;
		SteadyRate m_Steady;                 // the generate / pass decision's rate (see SteadyRate)

		MouseTurn m_Mouse;

		// -- video mode --
		bool     m_bPts = false;             // the stream is timestamped (OnFrame)
		bool     m_bWaiting = false;         // the last paint held a frame for want of the next
		HistFrame m_Pend[ kVideoLookahead ]; // announced, not yet promoted
		int      m_nPend = 0;

		// -- the output sequence in progress --
		HistFrame m_Hist[ kHistoryMax ];
		int      m_nDepth = kHistory;          // real frames kept: kHistory, more with a delay
		double   m_flDepthLowMs = 0.0;         // how long the wanted depth has been lower than m_nDepth
		double   m_flDtMs = 0.0;               // real time since the previous paint (capped), ms
		int64_t  m_nRampV = 0;
		bool     m_bRampV = false;
		int      m_nHist = 0;
		bool     m_bTauValid = false;
		int64_t  m_nTauLast = 0;
		int64_t  m_nNextDue = 0;             // the cadence accumulator, ns (0 = none)
		bool     m_bExpectPaint = false;     // we asked for the next tick's repaint
		bool     m_bHavePair = false;
		uint64_t m_PairPrev = 0, m_PairCurr = 0;
		int      m_nPairSynths = 0;
		uint64_t m_ulOutSeq = 0;
		bool     m_bNeedReset = false;
		double   m_flDelayMs = 0.0;
		double   m_flBlurMs = 0.0;           // the last output's blur window, ms of content time
		Decision m_Last;
		Cause    m_Cause = Cause::Unknown;

		// -- the plan --
		Plan     m_Plan;
		uint32_t m_uCfgKey = 0xFFFFFFFFu;
		bool     m_bGenInit = false;
		bool     m_bGen = false;
		bool     m_bFlipPend = false;    // the opposite of m_bGen has held since m_ulFlipSince
		Ns       m_ulFlipSince = 0;
		bool     m_bExtra = false;       // ExtraTimer(), as of the last Evaluate
		bool     m_bExtraPrev = false;   // its hysteresis memory (survives pass-through gaps)

		// -- the lag-spike buffer --
		Spike    m_Spikes[ kLagSpikeMax ];
		int      m_nSpikes = 0;
		int      m_nSpikesTotal = 0;           // inlier spikes this session
		double   m_flSpikeEwma = 0.0;          // their long-run mean size, ms
		double   m_flBufMs = 0.0;              // D_buf: the live, ramped buffer
		double   m_flTargetMs = 0.0;
		double   m_flLowMs = 0.0;              // how long D_buf has been above its target by the shrink band
		double   m_flStarveMs = 0.0;           // the stall credit: a spike's size beyond the delay applied, until the next UpdateBuffer
		Ns       m_ulExtraNs = 0;              // the manual extra delay + D_buf, as of the last Evaluate
		Ns       m_ulGapNs = kGapResetNs;      // a gap longer than this between real frames drops the history
		double   m_flLagMaxMs = 50.0;          // the settings last read
		double   m_flLagLookbackNs = 300e9;
		Ns       m_ulLagLastAt = 0;
		double   m_flLagShownMs = 0.0;         // ... if it is inside the window
		int      m_nLagInWindow = 0, m_nLagOutliers = 0;

		// -- cost guard --
		bool     m_bCostBlocked = false;
		Ns       m_ulCostBlockedAt = 0;
		bool     m_bProbing = false;
		Ns       m_ulProbeStart = 0;
		uint32_t m_uProbeSeq = 0;

		// -- status --
		struct StatusWin
		{
			Ns       end = 0;
			uint64_t outputs = 0;
			uint64_t arrivals = 0;
		};
		StatusWin m_Win[ kStatusWindows ];
		int      m_nWin = 0;
		uint64_t m_nArrivalsWin = 0;
		Ns       m_ulLastSynthAt = 0;
		bool     m_bHaveSynth = false;
		uint64_t m_nOutputs = 0;
		bool     m_bStatusStarted = false;
		Ns       m_ulStatusAt = 0;
	};
}
