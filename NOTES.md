# Quincke roller simulator: notes

These notes explain the physics behind each stage, why each modelling choice was made, and what the results do and do not show. They are written so you can extend and explain the code.

Paper: Reyes Garza et al., "Magnetic Quincke rollers with tunable single-particle dynamics and collective states", Science Advances 2023, doi 10.1126/sciadv.adh2522. The paper is experimental and gives no model equations, so the model here is assembled from the standard Quincke literature (mainly Pradillo, Karani and Vlahovska 2019, arXiv 1907.09308) plus the magnetic numbers the paper does give.

**Updated 23 Dec 2026.** Rolling speed is now fitted to the paper's Fig. 1C. It was 5 to 9 times too fast before. All stages were rerun and the results below are the new ones. Some earlier "matches" in stage 4 turned out to depend on the wrong speed (section 9). The old version is kept locally in `backup_2026-12-23_before_speed_fix/`, not in the repository.

## Files

| File | What it does | Run time |
|---|---|---|
| quincke_core.py | All shared physics and parameters. Start reading here. | instant |
| stage1_single_roller.py | One roller in a DC field: threshold, spin rate, speed | about 1 min |
| stage2_magnetic_steering.py | Uniform magnetic field steers the roller | about 5 min |
| stage3_gradient_traps.py | Field gradients: constant force and a quadratic trap | about 1 min |
| interactions.py | Forces between rollers: contact, magnetic dipoles, electric dipoles, optional alignment | instant |
| stage4_many_rollers.py | Hundreds of interacting rollers: chains, gradient crowding, trap vortex | A about 6 min, B and C up to about 13 min, then `plot` (uses several CPU cores) |
| stage5_chain_tuning.py | Chains again, with two retuned force settings, checked against Fig. 2C | about 4 min on 10 cores |
| stage6_twitching.py | Twitching at strong drive: chains, piles and vortex | chains 5 min, piles about 55 min on 12 cores, vortex about 25 min |
| electrode_model.py | One bead near an electrode with uneven charging (ref. 33's mechanism) | instant |
| stage7_twitch_cause.py | Does twitching start by itself from that mechanism? | about 6 min on 12 cores |
| crowd_model.py | A crowd in which every bead has its own surface charge, and beads turn each other through the oil | instant |
| stage8_vortex.py | Does a twitching crowd turn itself into a vortex? | three parts, 20 to 25 min each when run side by side |
| crowd2.py, crowd_kernel.c | Crowd with both electrodes, neighbours' electric field and calculated forces (needs gcc, compiles itself) | instant |
| stage9_full_crowd.py | Vortex, restarts, chains and piles with nothing fitted between beads | 7 to 8 min each, piles 18 min, all four at once |
| **simulate.py**, simulate_kernel.c | **The one to use: fitted simulation of chains, piles and vortex** (needs gcc, compiles itself) | one case 5 s to 1 min, all checks 6 min, movie 1 min |
| live3d.html (made by live3d.py, live3d_template.html, live_sim.js) | 3D page that runs the fitted simulation live, with sliders for E and B. live_sim.js is simulate_kernel.c rewritten for the browser, with weak far forces refreshed every fifth step and a coarser step in strong-drive piles | page 1 s |
| view3d.html (made by view3d.py, view3d_template.html) | 3D page that replays recorded runs of simulate.py: open it in a browser. The motion is flat, as in the simulation; the turning of the beads is drawn as rolling without slipping, not simulated | page 1 s, new runs about 3 min |
| stage4_force_test.py | Switches the electric force on and off to see what causes clumping | about 1 min |

Run any stage with `python3 <file>`. It needs NumPy, SciPy and matplotlib and writes its PNG next to itself.

## 1. The physical picture

A silica sphere (21.6 um across) sits on the bottom electrode of a thin cell filled with a weakly conducting oil. A vertical DC field E is applied.

- **Charge builds up on the sphere's surface.** Ions in the oil pile up on the sphere faster than the sphere itself can respond, so the induced dipole P points against the field. That is an unstable arrangement.
- **Quincke rotation.** If the sphere tilts slightly, the dipole is no longer aligned with E, so there is a torque P x E. Above a threshold field E_Q this torque wins over the time the charge takes to relax, and the sphere spins steadily about a horizontal axis. Which horizontal axis is random.
- **Rolling.** A sphere spinning next to a wall rolls. It slips, so it moves at v = f a Omega with f below 1.
- **Magnetic control.** The sphere contains iron oxide nanoparticles, so it has an induced magnetic moment and a weak built-in easy axis. A horizontal magnetic field grabs that axis and so sets the spin axis, which sets the direction of travel. A field gradient pulls the whole particle.

Everything is overdamped. The Reynolds number is about 1e-4, so inertia is negligible: forces and torques balance drag instantly, and velocities follow directly from forces.

## 2. Equations (quincke_core.py, function `rates`)

**Dipole relaxation (Maxwell-Wagner):**

dP/dt = Omega x (P - chi_inf E) - (P - chi_0 E) / tau

- The second term says P relaxes toward its static value chi_0 E over the time tau = (eps_m / sigma_m)(S + 2)/(R + 2).
- The first term says the spinning surface carries charge around with it. This feedback is what makes the rest state unstable.

**Torque balance:**

zeta Omega = P x E + magnetic torque

**Magnetic torque from the easy axis n:**

T_mag = alpha m(B) B (n.b)(n x b)

This comes from an energy U = -(1/2) alpha m B (n.b)^2. It is zero when n is parallel or antiparallel to the field direction b, because an easy axis has no head or tail.

**Easy axis turns with the body:**

dn/dt = Omega x n

**Induced magnetic moment (the paper's Frohlich-Kennelly fit):**

m(B) = m_s k B / (m_s + k B)

**Velocity:**

v = f a (Omega x z) + F / gamma_t

**Analytic results the code should reproduce:**

- E_Q^2 = 2 sigma_m mu (R + 2)^2 / (3 eps_m^2 (S - R))
- Omega = (1/tau) sqrt(E^2 / E_Q^2 - 1) above threshold

## 3. Parameters and where each comes from

| Symbol | Value | Source |
|---|---|---|
| radius a | 10.8 um | paper |
| oil conductivity sigma_m | 1e-8 S/m | paper |
| threshold E_Q | 0.6 V/um | paper (measured) |
| saturation moment m_s | 4.5e-11 A m^2 | paper |
| initial slope k | 2.4e-9 A m^2/T | paper |
| oil viscosity mu | 1.34 mPa s | assumed (n-dodecane) |
| oil permittivity | 2.0 eps0 | assumed |
| silica permittivity ratio S | 1.95 | assumed |
| silica conductivity ratio R | 0 | assumed (insulator) |
| slip factor f | 0.021 | fitted to four speed peaks read off Fig. 1C |
| translational drag factor | 3.0 x free Stokes | assumed (estimate for a hovering sphere) |
| wall factor kappa on in-plane spin drag | 6.16 | fitted so E_Q = 0.6 V/um |
| drag factor for spin about the vertical | 1.202 | assumed (sphere touching a plane) |
| anisotropy strength alpha | 0.1 | assumed, constrained by stage 2 |

Derived: tau = 3.5 ms, translational drag gamma_t = 8.2e-7 N s/m.

## 4. Modelling choices, and why

1. **Lumped wall factor kappa.** The far-from-wall formula gives a threshold of 0.24 V/um, while the paper measures 0.6. Rather than guess a full near-wall theory, one factor on the spin drag absorbs the difference. This keeps the measured threshold exact, but it means the absolute spin rate depends on this one fit.
2. **Slip factor fitted to Fig. 1C.** The histogram peaks, read off by eye, are about 25, 35, 53 and 101 um/s at 0.67, 0.76, 0.84 and 0.93 V/um. One constant f gives 33, 51, 64 and 78. The measured speed rises more steeply than the model, so a constant f is only an approximation. The old value (0.145, from an assumed 10 nm gap) contradicted the paper, which says the particles mostly hover. The drag was lowered from 4.7 to 3.0 times Stokes for the same reason; that is a far-field estimate (range about 2.7 to 3.3), not a measurement. A hovering sphere also has little extra rotational drag, so the wall is probably not the real reason for kappa = 6.2.
3. **Different drag for spin about the vertical axis.** Spin about the vertical is what turns a roller. A sphere touching a wall resists it much less than in-plane spin, so using the same drag would make turning about 5 times too slow.
4. **Uniaxial easy axis with strength alpha.** The paper says the anisotropy is "weak" but gives no number. Stage 2 shows alpha must be at least about 0.05 for the spin axis to lock to an 11 mT field, which the paper observes. So alpha = 0.1 is a value consistent with the paper, not a measured one.
5. **Reduced model for stage 3** (see section 7).
6. **Interactions only in stage 4.** Stages 1 to 3 simulate independent rollers. Stage 4 adds point-dipole forces between rollers (section 9), which is the simplest choice and also the least certain part of the model.

## 5. Stage 1 results: one roller

- The simulated spin rate matches the analytic curve at every field tested.
- The threshold is 0.6 V/um, by construction of kappa.
- Rolling speed rises from about 21 um/s at 1.05 E_Q to about 90 um/s at 1.7 E_Q (fitted, see section 4).
- Spin was not fitted to the spin data: at 0.81 V/um the model gives about 41 Hz, and the supplement shows about 47 to 50 Hz for some chain particles (figs. S2, S3).
- v is much less than pi f d, as the paper states.
- From rest, each roller picks a random direction and runs straight.
- **Not reproduced:** the twitching above 1.7 E_Q. This single-dipole model has no mechanism for it at this particle size (particle inertia is far too small for the known inertia-driven chaotic regime). Stage 6 adds it as a rule (section 9c).

## 6. Stage 2 results: steering with a uniform field

- **The spin axis locks to B.** With alpha at or above about 0.05, every roller's spin axis lines up with an 11 mT field, so it rolls at right angles to the field, as in the paper. Below that, some rollers end up spinning about an axis perpendicular to B: the easy axis tumbles with the body and only feels the field on average. Near the threshold, locking is slow (seconds), and stronger electric driving (faster spin) needs more anisotropy.
- **Turning.** When the field turns 90 degrees over 20 ms, the roller's heading completes 90% of the turn about 20 ms after the field starts moving, so it essentially follows the field. When the field turns over 200 ms (like the paper's rotating magnets), the roller follows the field with almost no lag, consistent with the paper's "90 degree turns at least down to 200 ms".
- **A subtle point.** An instant 90 degree jump in field direction leaves the easy axis exactly halfway between turning left and turning right, so the turn direction is random. A first version of this stage drew staircases instead of squares for exactly this reason. Rotating the field over a finite time, as real magnets do, fixes the turn direction.
- **Squares.** With the paper's wait times (1.5, 2, 2.5, 3 s) the total path is 385, 514, 642 and 771 um. The paper's Fig. 4C shows about 420, 515, 695 and 770 (read by eye). These were not used in the fit. The paper does not give the drive field for Fig. 4C; the model uses 1.4 E_Q.

## 7. Stage 3 results: gradients and traps

**Force check.** At 190 mT the Frohlich-Kennelly moment is 91% of saturation, inside the paper's "90 to 95%". Times 25 T/m, that gives 1.02 nN, against the paper's 1.0 nN. The paper's 2.2 nN at 50 T/m needs 98% saturation, which is plausible for the stronger magnet.

**The force is strong.** 1 nN over the near-wall drag gives a drift of about 1250 um/s, about 20 times faster than rolling itself (64 um/s at 1.4 E_Q). Gradients are therefore a strong control, not a small correction.

**Reduced model, and why it is safe.** In 20 to 190 mT fields the easy axis snaps to the field in well under a millisecond, which makes the full model slow to integrate over seconds to minutes. Once a roller spins steadily, only three things matter on long times: x, y, and the angle psi of its spin axis. The model keeps:

- speed fixed at the stage 1 value;
- the spin axis relaxing toward the local field line through d(psi)/dt = -Gamma sin(psi - phi) cos(psi - phi), with Gamma = alpha m(B) B / zeta_z.

That equation has the exact solution tan(psi - phi)(t) = tan(psi - phi)(0) exp(-Gamma t), so large time steps stay stable. Checked against the full model for 1 s in the trap, the two agree to better than 0.1 um over a 64 um path (left panel of the stage 3 figure).

**Constant force (25 T/m magnet, field along the gradient; the paper's Fig. 3C has this direction but a stronger magnet).**

- Rollers lock their spin axes along the field, roll sideways and drift at about 1240 um/s toward the strong-field side, matching force / drag.
- Within 2 s all of them sit at the wall.
- With no interactions nothing pushes back, so a single-particle model cannot give the smooth "sedimentation-like" profile the paper reports. That profile has to come from crowding and collisions between rollers, which is stage 4.

**Quadratic trap (assumed geometry).** The force is -k r, sized to 1 nN at 600 um. The in-plane field points outward with strength growing as r (20 mT at 600 um). The vertical field above the magnet is ignored. Results:

- Because the field is radial, each roller's spin axis points outward, so it rolls around the centre.
- To keep turning, its spin axis has to lag slightly behind the field line. That lag points it a little outward, which balances the inward pull.
- This predicts a ring of radius r* = (v^2 zeta_z gamma_t / (alpha k G_R^2 k_trap))^(1/4), about 25 um.
- The simulation puts all 300 rollers on that ring within about 2 s, half going clockwise and half counter-clockwise.
- The paper instead sees a dense crowd filling the centre that rotates one way together, and that reverses direction when the drive is switched off and on. Neither the single direction nor the reversal can come from independent rollers, so both point to interactions (stage 4). The ring radius depends on several assumed numbers, but only weakly, through the fourth root. At 25 um it is about one particle diameter, so real rollers would collide there.

## 9. Stage 4 results: many interacting rollers

**What was added (interactions.py).** Each roller in the reduced model now feels three forces from its neighbours:

- a contact spring that stops overlap;
- magnetic dipole forces between the induced moments (head to tail attract, side by side repel);
- electric dipole forces between the tilted Quincke dipoles P, including each dipole's mirror image in the bottom electrode. Two rollers rolling the same way side by side repel, and the repulsion grows with the drive. This is the effect the paper uses to explain why strong drive breaks chains.

An optional alignment rule (neighbours tend to roll the same way, rate A per neighbour) stands in for the hydrodynamic and electrostatic alignment known from ordinary Quincke rollers (Bricard et al., Nature 2013). It is an assumption, tested with A = 0 and A = 30 per second.

**A. Chains (periodic box, 200 rollers, 10% coverage, 20 s, two random starts, the paper's drive fields).** Percent of rollers in groups of 3 or more:

| Field | 0.67 V/um | 0.84 | 0.93 | 1.01 |
|---|---|---|---|---|
| 3 mT | 40 | 99 | 100 | 99 |
| 8 mT | 97 | 98 | 99 | 100 |
| 11 mT | 97 | 97 | 98 | 98 |

- **Matches:** at 8 mT and 0.67 V/um, long chains form along the field, as in Fig. 2C.
- **Does not match:** the paper's chains break into short pieces and single rollers by 1.01 V/um. The model forms compact clumps instead.
- **Does not match:** 5 s after the field is switched off, 40% are still grouped at 0.67 V/um and 98 to 100% at higher drive. The paper's chains fall apart.

**Cause (stage4_force_test.py, 10 s, one random start).** Percent in groups of 3 or more:

| Electric force | 0 mT, 0.67 V/um | 0 mT, 1.01 | 8 mT, 0.67 | 8 mT, 1.01 |
|---|---|---|---|---|
| none | 12 | 12 | 97 | 100 |
| vertical dipole part only | 0 | 2 | 92 | 100 |
| full (as in stage 4) | 48 | 100 | 93 | 100 |

The in-plane part of the electric dipole makes rollers stick without any magnet, so it is too strong or needs screening. Removing it is not enough: chains at 8 mT still do not break at strong drive. Some repulsion that grows with drive is missing, possibly hydrodynamic (the paper names faster rotation as one reason chains break).

**B. Gradients with crowding (300 rollers, field directions from Fig. 3A-C).** In all three cases rollers pack against the strong-field wall: 90% lie within 162 um (z), 116 um (x) and 117 um (y, stronger magnet), and a fully packed layer would be about 153 um deep. So the model gives a jammed layer, not the spread-out profile of Fig. 3. The softer profile reported here earlier came from the too-high speed. Two likely reasons: the paper used 1.2 to 2.3 V/um, in the twitching range, which the model lacks (it ran at 0.84 V/um), and rolling at 64 um/s is weak against a 1250 um/s drift.

**C. Quadratic trap (300 rollers).** Order stays near zero (about -0.1) with or without the alignment rule, and there is no clean reversal after the drive is paused. The partial vortex reported earlier also depended on the too-high speed. The paper ran this at 1.2 to 1.6 V/um, again in the twitching range.

**Numerical notes.** Dipole forces are capped at contact distance; without that, overlapping particles collapse and part B blows up. Part B uses a smaller step (4e-5 s). In a 0.8 s test, halving it changed the pile depth by at most about 10%. Overlaps still reach about 13% of a diameter in A and up to 18% in that B test.

**Summary of stage 4.** Only chain formation at weak drive matches the paper. Chain break-up, the spread-out piles and the vortex do not. The pair forces and the twitching state are the missing physics.

## 9b. Stage 5 results: retuned forces between rollers (24 Dec 2026)

**Targets.** Rollers were detected in the four Fig. 2C images (8 mT) and those in groups of 3 or more counted, with neighbours defined as closer than 1.25 diameters. One image per drive, 50 to 60 rollers each, so the paper numbers are rough. The model now uses the same coverage (about 6.5%).

**What changed.** Two settings in interactions.py, both off by default so stage 4 is unchanged:

- `inplane = 0.7`: neighbours see 70% of the in-plane electric dipole.
- `k_spin`: an extra repulsion growing as spin rate squared, 0.375 nN at contact at 1.01 V/um, falling as 1/r^4.

They were tuned on 10 s scans at 8 mT, then fixed. They are fitted, not derived: they show what kind of force is needed, not where it comes from.

| Drive [V/um] | Paper, 8 mT | Model, 8 mT (three starts, 40 s) | Model, magnet then off for 10 s |
|---|---|---|---|
| 0.67 | 100 | 91, 90, 95 | 0, 0, 0 |
| 0.84 | 96 | 100, 99, 96 | 62, 48, 56 |
| 0.93 | 81 | 92, 84, 83 | 32, 36, 31 |
| 1.01 | 35 | 52, 68, 61 | 25, 17, 8 |

- **Now right:** stronger drive breaks chains at 8 mT.
- **Not used in tuning, agrees:** at 19.8 mT and 0.84 V/um rollers stay chained (98 and 100%), as in Fig. 2E. This is a weak test, since strong fields favour chains anyway.
- **Not used in tuning, partly agrees:** chains fall apart fully with the magnet off at 0.67 V/um, but many groups remain at 0.84. The paper says they fall apart, without giving a fraction.
- **Still off:** too many short chains and too few single rollers at 1.01 V/um. That drive is where twitching starts, which the model lacks. The side-by-side bundles at 0.84 V/um are also much weaker than in the paper.
- **Prediction to test:** at 19.8 mT chains should survive even at 1.01 V/um (100%). The paper does not show this case.
- Halving the time step gave 82 vs 78% at 0.93 and 45 vs 45% at 1.01.

Parts B and C of stage 4 are rerun with these forces in stage 6.

## 9c. Stage 6 results: twitching (24 Dec 2026)

**The rule (class `Twitch` in interactions.py, off by default).** The paper's reference for twitching (ref. 33, Zhang et al., PRL 126, 258001, 2021, arXiv 2102.05237) measured a regular oscillation, not random flips. It attributes this to uneven charging near the electrode, not inertia.

- **Frequency:** omega = 0.09 (E/E_c)/tau from ref. 33, with E_c = 0.24 V/um, the threshold far from walls. This gives about 17 Hz at 1.01 V/um. Ref. 33 used 10 um polystyrene spheres, so carrying it over is an assumption.
- **Share of beads oscillating:** 0 up to 0.93 V/um and 0.35 at 1.01, from splitting the Fig. 1C histogram into a slow and a fast part (0.3 to 0.4 fit well). The straight line from there to 100% at about 1.16 V/um is assumed.
- **Switching:** near the onset beads switch between rolling and oscillating. The switching time is unknown; 0.5 s and 5 s were tried.
- The stage 5 forces were kept as they were, and nothing was tuned to the results below.

**Chains at 1.01 V/um, 8 mT (three starts, 40 s; paper about 35%).**

| Twitching | % in groups of 3+ | Magnet then off 10 s |
|---|---|---|
| none | 52, 68, 61 | 25, 17, 8 |
| rule, switch 0.5 s | 55, 53, 49 | 0, 0, 0 |
| rule, switch 5 s | 78, 69, 81 | 2, 7, 8 |
| all beads oscillate | 4, 6, 5 | 0, 0, 0 |

- **Better:** with the magnet off, chains now fall apart (fully with 0.5 s switching).
- **Not fixed:** still too many chains with the magnet on. The change from 60 to 52% is within the scatter, and slow switching makes it worse.
- At 19.8 mT chains still survive (100, 100, 99%), so the stage 5 prediction holds.
- Half time step: 61, 42, 52% against 55, 53, 49%.

**Piles (Fig. 3A-C, 275 beads, 400 um of wall, 6 s).** Depth holding 90% of the beads, relative to zero drive. Paper values are measured from the darkness of one image each, so they are rough.

| Drive [V/um] | 3A paper | no twitching | twitching | 3B paper | no twitching | twitching | 3C paper | no twitching | twitching |
|---|---|---|---|---|---|---|---|---|---|
| 1.2 | 1.13 | 1.04 | 1.03 | 1.37 | 1.01 | 0.96 | 0.97 | 1.07 | 1.06 |
| 1.9 | 1.32 | 1.22 | 1.11 | 1.51 | 1.16 | 1.04 | 1.18 | 1.20 | 1.10 |
| 2.3 | 1.53 | 1.36 | 1.14 | 2.11 | 1.29 | 1.08 | 1.34 | 1.34 | 1.14 |

- **Now right in direction:** the stage 5 repulsion makes piles taller with drive, without being tuned to it.
- **Too weak** in 3A and 3B, and twitching makes it weaker, because an oscillating bead has on average half the spin repulsion. The paper's piles also have a loose, gas-like top that the model lacks.
- **3C is not reliable:** beads overlap by up to 42% of a diameter, so its agreement without twitching should not be trusted.
- Accuracy: one half-step check (3B, 2.3 V/um) gave 247 against 228 um. Halving the step also stiffens the contact, and the zero-drive pile was not rechecked, so differences below about 10% mean little. Overlaps are 4 to 9% in 3A and 10 to 23% in 3B.

**Vortex (trap, 1.2 V/um as in Fig. 3H, 300 beads, one start).** With twitching the mean swirl is zero, with or without alignment: a bead that only oscillates goes nowhere. Without twitching but with alignment it swirls at up to about 50 um/s, but this fades and returns, with no regular reversal. The paper sees a steady vortex, so its beads must keep some net rolling at 1.2 V/um, at least in a crowd. Full oscillation above 1.16 V/um is therefore wrong for the trap.

**Summary of stage 6.** Twitching explains why chains fall apart when the magnet is removed at 1.01 V/um. It does not explain the piles or the vortex, and as modelled it makes both worse.

## 9d. Stage 7 results: twitching from its cause (24 Dec 2026)

**The model (electrode_model.py).** This follows Zhang et al. (ref. 33): near an electrode the oil runs short of ions, so the underside of the bead charges more slowly than the top. The surface charge is a sum of spherical harmonics, and mirror images stand in for one or both electrodes. Ref. 33 used finite elements instead. Nothing is fitted. The charging profile, the gap under the bead (0.1 a) and the wall drag (1.45) are taken from ref. 33.

**Checks.** Far from walls, threshold and spin match exact theory to at least 6 digits. For ref. 33's bead, which they report twitching from 3.7 E_c with a swing of about 200 degrees, the model twitches from rest at 4.0 E_c but not at 3.5, with a swing of about 220 degrees. omega tau is 1.34 at 5.3 E_c, against about 1.35 read off their Fig. 4e. More harmonics (lmax 8, 10, 12, 14, 16) do not change the results.

**Main result: rolling and twitching are both stable.** With both electrodes and ref. 33's profile:

- Twitching exists from 0.90 V/um up (0.85 with one electrode). The paper sees it above about 1.0.
- Rolling is stable at every drive tried, up to 4 V/um.
- Started from rest, 24 of 24 random starts twitch at each drive from 0.93 to 1.6 V/um, and none at 0.84.
- A bead that is already rolling while the drive rises slowly keeps rolling.

**Switching at 1.2 V/um (8 tries each).**

| Disturbance | Result |
|---|---|
| knock of up to 30% of the charge on a rolling bead | none start twitching (12% at 50 to 80%) |
| same knocks on a twitching bead | 0% roll at 10%, 25% at 30%, 38% at 50 to 80% |
| 50 ms push on a twitching bead, 16 / 24 / 32 Hz | 25 / 88 / 100% roll, and keep rolling after the push ends |

For scale, the ordinary Quincke spin is 79 Hz at this drive. So neighbours that drag a bead round could turn a twitching crowd into a rolling one. That is a possible reason for the vortex at 1.2 V/um and for the mixed speeds at 1.01 V/um. Stage 8 tests the vortex.

**How firm is the starting drive?** Lowest drive with twitching, both electrodes: 0.75 V/um for a gap of 0.03 a, 1.05 for 0.2 a, 1.30 for 0.3 a; 0.80 for wall drag 1.2, 1.05 for 2; 1.00 for S = 1.7, 0.80 for 2.3. Using the estimated ion-starved layer (about 7 um at 1.01 V/um) as the profile instead gives 1.4 to 1.6 V/um from rest. So about 1 V/um is natural for this mechanism, but the close match is partly luck. With even charging the bead never twitches.

**What does not match.**

- **Threshold:** beads start spinning at 0.23 V/um, not 0.6. Raising the wall drag to the fitted 6.2 (kappa in stage 1) moves twitching to 1.85 V/um, so one drag cannot fix both. Ref. 33's own beads also start at about 2.5 times E_c, so something is missing in both cases.
- **Frequency:** about 45 Hz at 1.01 V/um, against 17 Hz from ref. 33's measured rule. Their model is also about 2.5 times faster than their measurements.
- Spin is too fast below twitching: 81 Hz at 0.84 V/um, while the supplement shows about 47 to 50 Hz at 0.81.

**Tests for the lab.** At about 1.2 V/um, a sudden switch-on should give twitching, and a slow ramp from about 0.7 V/um should keep the beads rolling. The model says this difference should be large. 

## 9e. Stage 8 results: the vortex from twitching beads (24 Dec 2026)

**Read with stage 9, which corrects this.** (1) The push was set 1.45 times too weak: a bead near the wall needs 1.45 times more torque to spin, so it stirs the oil that much harder. Coupling 1.45 below is the real one-wall estimate, and the vortex at 1.75 is only 1.2 times above it. (2) The top electrode was ignored for the flow, and it removes most of the longer-range push. The stage 8 vortex depends on that.

**The model (crowd_model.py).** The two-state rule planned after stage 7 was not needed. Every bead carries its own surface charge (the stage 7 model, both electrodes), so twitching and rolling are results. Forces between beads are those of stage 5, and the trap is the assumed one of stage 3.

**New ingredient: beads turn each other through the oil.** A spinning bead is treated as a point torque above a no-slip wall (Blake and Chwang 1974), and a neighbour turns at half the local vorticity. Touching beads turn each other by about +6% of their spin side by side and -5% front to back; further than about 3 radii both are positive. `coupling` multiplies this. 1 is the estimate, which is rough for touching beads and ignores the top electrode.

**Left out:** the flow carrying neighbours along, and neighbours' electric fields changing how a bead charges (a known cause of alignment, Bricard et al. 2013).

**Checks.** No slip at the wall and zero divergence hold; far from the wall the exact values 1/8 and -1/16 at contact are recovered; twitching frequency and swing do not change from lmax 4 to 10; stage 6 runs are bit-identical after the change to interactions.py. Single runs are chaotic, so a finer step gives a different run, not the same one: with half the step 2 of 4 starts gave a full vortex, against 4 of 6. One charge substep per step is unstable at strong coupling; use 2.

**Strength of the push (1.2 V/um, 300 beads, 2.5 s, six starts each).** "Full vortex" means net order above 1 (it can pass 1 because pushed beads spin faster than a lone one).

| Coupling | Beads rolling | Full vortex |
|---|---|---|
| 1.0 | 0% | 0 of 6 |
| 1.25 | 6% | 0 of 6 |
| 1.5 | 45% | 0 of 6 |
| 1.75 | 99% | 4 of 6 |
| 2.0 | 100% | 5 of 6 |
| 3.0 | 100% | 4 of 6 |
| 4.0 | 100% | 3 of 6 |
| 6.0 | 99% | 4 of 6 |

Beads start by twitching. Above about 1.75 they go over to rolling, mostly within a second, and a full vortex turns the same way from centre to edge at 115 to 130 um/s. Otherwise the crowd stays split, with beads rolling both ways.

**Controls (four starts each, 2 s).**

- **Even charging (no twitching):** order 0.17 to 0.25 at coupling 3, never a vortex. Beads commit to a direction at once and stay split. So in this model twitching helps the crowd agree.
- **All beads rolling at the start, in random directions:** no vortex at coupling 0 or 1. Higher coupling was not tried.
- **Only neighbours within 3 radii push:** no vortex at coupling 3. The longer-range part matters, and that is the part the top electrode would weaken.
- **1.6 V/um, coupling 3:** 8% roll, no vortex. The paper ran the trap at 1.2 to 1.6 V/um.
- **Crowd size, coupling 3:** 100 beads gave one vortex in four, 600 beads none (order up to 0.65). The paper's crowd is much larger.

**Restarts (drive on 2 s, off 1.5 s, six times, eight starts).** A full vortex forms in 24 of 48 spells. Where two full spells follow each other, the direction flips 6 times and stays 4 times, which is what chance gives. The paper's Fig. 3I flips every time (5 s on, 5 s off). In the model the charge leaks away within milliseconds of switching off, so only the bead positions carry over, and they do not set the direction.

**Summary of stage 8.** A twitching crowd can organise itself into a one-way vortex, so twitching and the vortex are not in conflict. It needs a push about twice the flow estimate, it is not reliable, and it does not reverse. Whether the factor of two is real is open.

## 9f. Stage 9 results: nothing fitted between beads (24 Dec 2026)

**What was added (crowd2.py).** Each part can be switched off.

- **Flow between two plates.** Point torque between two no-slip walls, solved in Fourier space. It turns neighbours and also carries them along.
- **Electric field of neighbours.** Each bead's charge and dipole, with all images in both electrodes, changes how its neighbours charge (up to l = 3).
- **Forces from the actual charges.** These replace the assumed steady dipole and both fitted settings of stage 5.
- Single-bead speed and translational drag are still the fitted or assumed values of stage 1.

**Checks.** With the top plate far away the flow matches Blake's one-wall formula to about 1e-4. The electric potential matches a direct image sum. For random pairs, neighbour-induced spin and force match a brute-force calculation to 4 or 5 and about 3 digits. A lone bead keeps its spin and speed.

**Vortex (300 beads, 2.5 s, four starts).** Net order is the share of beads turning one way minus the other.

| Case | 0.95 V/um | 1.0 or 1.05 | 1.1 | 1.2 |
|---|---|---|---|---|
| 35 um cell (the paper's usual height): beads rolling | 100% | 99% (1.0) | 63% | 1% |
| 35 um cell: net order | 0 to 0.10 | 0 to 0.03 | 0 to 0.05 | 0 to 0.01 |
| no top plate: net order | 0.98, 0.94, 0.89, 0.58 | 0 (1.05) | not run | 0 |

- **In a 35 um cell there is no vortex.** Twitching beads do turn into rolling ones just above the model's twitching onset (0.9 V/um), but beads one behind the other prefer opposite spins, like gears. The crowd swirls at up to about 200 um/s, carried by the flow, but this wanders and changes sign while the drive is on (4 s spells, 0.95 and 1.05 V/um, five starts each). A 29.7 um cell also gave no vortex in 2 to 3 s runs).
- **Without the top plate a one-way vortex forms** at 0.95 V/um. With half the time step 6 of 8 starts reach order 0.88 or more. It turns at about 3 mm/s, about 30 times the speed of one rolling bead, which is not believable. The window is narrow: nothing at 1.05.
- **Without being carried and without the electric field**, turning alone still gives order 0.73 to 0.84 there. Adding the electric field alone removes it (10% rolling).
- **The electric field does not supply the missing push**, contrary to the guess after stage 8.
- **Restarts** (no top plate, 1.5 s on, 1 s off, five starts): direction after a restart shows no regular reversal. Spells were often too short for full order.

**Chains (30.9 um cell, 8 mT, 20 s, three starts, then magnet off 10 s).**

| Drive [V/um] | Paper | Model | Magnet off |
|---|---|---|---|
| 0.67 | 100 | 80, 81, 70 | 60, 69, 60 |
| 0.84 | 96 | 94, 91, 92 | 63, 42, 52 |
| 0.88 | not measured | 80, 87, 92 | 44, 28, 32 |
| 0.93 | 81 | 0, 0, 0 | 0, 0, 0 |
| 1.01 | 35 | 0, 0, 0 | 0, 0, 0 |

- **New:** strong drive breaks chains with no fitted force. They break when beads start twitching.
- **Too early and too sudden** compared with the paper, in line with twitching starting at 0.9 instead of about 1.0 V/um, and in all beads at once.
- **Worse than stage 6:** with the magnet off at weak drive, many groups remain. The paper's fall apart.
- Half step: 77 and 77% at 0.84 (against 90 and 93 at the same time), 82 and 85% at 0.88 (82 and 85). So errors of about 15 points are possible.

**Piles (35 um cell, 4 s, one start, contact 4 times stiffer).** Depth relative to zero drive, model (paper).

| Drive [V/um] | 3A | 3B | 3C |
|---|---|---|---|
| 1.2 | 1.19 (1.13) | 1.04 (1.37) | 0.98 (0.97) |
| 1.9 | 1.28 (1.32) | 1.14 (1.51) | 1.07 (1.18) |
| 2.3 | 1.40 (1.53) | 1.25 (2.11) | 1.13 (1.34) |

- **Better than the stage 6 twitching rule everywhere at 2.3 V/um except 3C, which is about equal**, and with nothing fitted. 3A is close to the paper; 3B is far too weak.
- **3C can now be used:** worst overlap 8% instead of 42%.
- In 3A the absolute depth is too small even with the drive off (271 against 464 um), so the bead number or packing differs there.

**Summary of stage 9.** Calculated forces give the right trend for chains and piles without fitting. The vortex is not reproduced in the paper's geometry. The likely weak point is the flow between beads: point torques are poor for beads that nearly touch, and the carried speed is far too high without the top plate. What fixes the direction and makes it reverse is still unknown.

## 9g. The fitted simulation (simulate.py, 24 Dec 2026)

Stages 1 to 9 ask what follows from the physics. This one is built to behave like the experiment. It is a description, not an explanation.

- **From physics:** contact, magnetic forces, pull of the magnet, turning to the field, drag (values of section 3).
- **Read from measurements:** rolling speed (Fig. 1C), share of twitching beads, twitching frequency. Speed is held at 110 um/s above 1.01 V/um, which is assumed.
- **Fitted:** repulsion at contact 0.36 nN at 1.01 V/um growing as (spin squared)^1.576, bead-to-bead spread 0.45, random motion 4e-8 m^2/s at 2.3 V/um growing as (E - 0.93)^2. The number of beads in each pile is set so the depth with the drive off matches.
- **Put in by hand:** in a crowd, beads stop twitching and roll the way their neighbours (and, in the trap, the whole crowd) do; on a restart 75% of beads start opposite to before. Ref. 10 of the paper reports such reversals in walled crowds. The simulation therefore does not explain the vortex or its reversal.

Results with starts not used in fitting (3 for chains, 2 for piles, 4 for the vortex):

| | Simulation | Paper (one image each) |
|---|---|---|
| Chains 0.67 / 0.84 / 0.93 / 1.01 V/um, % in groups of 3+ | 99 / 99 / 97 / 41 | 100 / 96 / 81 / 35 |
| Pile 3A growth at 1.2 / 1.9 / 2.3 | 1.04 / 1.36 / 1.63 | 1.13 / 1.32 / 1.53 |
| Pile 3B | 1.01 / 1.41 / 1.85 | 1.37 / 1.51 / 2.11 |
| Pile 3C | 1.01 / 1.13 / 1.34 | 0.97 / 1.18 / 1.34 |
| Vortex at 1.2 V/um | one-way (order 0.9), reversed at 10 of 10 restarts | steady, reverses every time |

- **Not used in fitting:** pile depths at 1.9 V/um (all within 7%), chains falling apart with the magnet off (0 to 5% left), chains surviving at 19.8 mT.
- **Weak spots:** chains at 0.93 V/um break too little; pile 3B at 1.2 V/um does not grow, while the paper's chains there move apart. Pile 3C has overlaps of 10%.
- **Rules switched off:** without the crowd rule there is no vortex. Without the memory rule a vortex forms but its direction after a restart is random. The whole-crowd pull was added because some starts froze into opposite patches at an earlier setting; with the final settings one start without it still worked.
- **Half time step:** chains 98, 100, 98, 46%; pile depths at 2.3 V/um change by up to 4%; the vortex is the same.
- Trust it between about 0.65 and 1.0 V/um for chains, 1.9 and 2.3 for piles, 1.2 and 1.6 for the vortex. Outside that it extrapolates.

## 10. Open questions worth asking an experimenter

1. Ref. 33 explains twitching by uneven charging near the electrode. Does that apply to these beads, and do beads in a dense crowd stop twitching and roll together? The vortex at 1.2 V/um suggests they do (sections 9c and 9d).
2. What makes the slip factor rise with drive (about 0.015 at 0.76 V/um, 0.028 at 0.93)? Do rollers change height?
3. How long does a bead twitch before it rolls again near 1.0 V/um? Tracking movie S2 would give this and the frequency (the model says about 17 Hz).
4. Which model of the electric interaction between rollers near the electrode should be used? Point dipoles with images make rollers clump even without a magnet. Stage 5 needs a repulsion growing with spin: is there a known hydrodynamic form for it?
5. What sets the vortex direction after the drive restarts? In the model nothing carries it over. Does the reversal survive a very long or a very short pause?
   What was the cell height in the vortex experiment? In the model the top electrode decides whether a vortex can form.
6. Which result to focus on next: chains, the gradient profile, or the vortex?

## 11. How to extend

- Replace point torques by a proper near-contact flow (Stokesian dynamics or boundary elements for two touching beads between plates). This decides between gears and a vortex.
- Find why twitching starts at 0.9 and rolling at 0.23 V/um in the bead model; both shift every crowd result.
- Give beads a spread in size and charging, so chains break gradually instead of all at once.
- Look for what remembers the vortex direction while the drive is off.
