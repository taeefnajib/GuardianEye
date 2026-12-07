# Building GuardianEye: teaching a camera to notice a fall, and not to cry wolf

*How I built a computer-vision fall-detection prototype for aged care, and what each false alarm taught me.*

![GuardianEye showing a potential fall: the alert banner, pose skeleton, rising detection signal and the incident card awaiting staff review](images/dashboard-fall-alert.jpg)

---

## The problem: falls are the biggest injury risk for older Australians

Falls are the leading cause of injury in Australia. According to the Australian Institute of Health and Welfare (AIHW):

- **Falls caused 253,800 hospitalisations in 2024–25.** That is 43.4% of all injury hospitalisations.
- **Falls caused 6,722 deaths in 2023–24.** That is 42.6% of all injury deaths.
- **Fall-related injuries cost the health system about $5.4 billion in 2023–24.** ([AIHW, *Injury in Australia: Falls*](https://www.aihw.gov.au/reports/injury/falls))

The burden falls mostly on older people. In 2019–20, falls among Australians aged 65 and over caused **about 133,000 hospitalisations and 5,000 deaths**. That was 77% of injury hospitalisations and 71% of injury deaths in that age group. Compared with people aged 15–64, older Australians were **8 times as likely to be hospitalised** after a fall and **68 times as likely to die** from one ([AIHW, *Falls in older Australians 2019–20*](https://aihw.gov.au/reports/injury/falls-in-older-australians-2019-20-hospitalisation/contents/summary)).

Where these falls happen matters. Most hospitalised falls in people aged 65+ happened at home (53%). **Residential aged care facilities were the next most common place, at 21%, or about 27,900 hospitalisations in one year** ([AIHW, *Where did falls occur?*](https://www.aihw.gov.au/reports/injury/falls-in-older-australians-2019-20-hospitalisation/contents/where-did-falls-occur)). A University of Queensland study followed 303 aged-care residents in NSW and WA: 281 of them fell during the study. From that sample, the researchers estimated that fall injuries in residential aged care could cost the health system **about $325 million a year** ([UQ News, 2025](https://news.uq.edu.au/2025-01-13-cost-falls-aged-care-uncovered)).

Preventing falls is the first line of defence. But some falls will still happen, and then **time matters**. A resident who falls in a room at night may not be found until the next check. Staff can't watch every room all the time. That is the gap I wanted to explore: **can a camera notice a likely fall within seconds and ask a human to check, without flooding staff with false alarms?**

## The solution: GuardianEye

GuardianEye is a **decision-support prototype**. It watches a CCTV-style video and, when it sees evidence of a potential fall, raises an alert for staff review. It does not diagnose anything, it is not a medical device, and it never claims that someone *has* fallen. It says "**Potential fall detected**" and waits for a human.

The demo dashboard has:

- **One camera view** with an optional pose skeleton and bounding box.
- **A detection signal**, a waveform of the model's fall score over time. It stays low during ordinary activity and rises at a likely fall. (It is an AI detection signal, not a heart-rate trace.)
- **An incident card** showing the timestamp, the score from each model, and a plain-language summary of the evidence. Staff can acknowledge the alert or mark it as a false positive.
- **A simulated notification.** The prototype never sends a real SMS, and the UI says "SMS simulated" so nobody is misled.

![A kneeling resident: the detection signal moves but never crosses the alert threshold, so no alert is raised](images/dashboard-kneel-no-alert.jpg)

*Kneeling used to trigger a false alarm. Now the detection signal moves but stays below the threshold.*

## How I built it

### Architecture

![GuardianEye architecture: video goes to a pose branch and a video branch, their scores are fused, an event engine decides when to alert, and the dashboard shows the result](images/architecture.png)

The core idea is a **hybrid** of two models that look at the same video in different ways:

1. **Pose branch.** **YOLO11n-pose** (Ultralytics) with **ByteTrack** finds the person and 17 body keypoints in every sampled frame. The keypoints are smoothed, normalised by body height, and fed as a 3-second sequence into a small **GRU** (a recurrent neural network). The GRU learns what the *motion of a fall* looks like, rather than relying on a single frame.
2. **Video branch.** A person-centred crop of the video goes into a **MobileNetV3 + LSTM** classifier that looks at 2-second clips. It sees appearance and context that a skeleton can't capture.
3. **Fusion.** Each branch's score is calibrated, then combined by a small **logistic-regression meta-classifier** into one *hybrid score*.
4. **Event engine.** A single high score is not an alert. A state machine (`IDLE → POSSIBLE_EVENT → FALL_CANDIDATE → ALERTED → COOLDOWN`) requires the evidence to persist, raises exactly **one incident per event**, and then applies a cooldown.

### Stack and tools

| Area | Tools |
| --- | --- |
| Frontend | Next.js, React, TypeScript, Tailwind CSS, a custom canvas waveform |
| Backend | Python, FastAPI, WebSockets, Pydantic, SQLite |
| Computer vision | OpenCV, Ultralytics YOLO11n-pose, ByteTrack |
| Deep learning | PyTorch (GRU, MobileNetV3 + LSTM), trained on an RTX 3060 |
| Classical ML | scikit-learn (calibration, logistic fusion) |
| Data | NumPy, pandas, ffmpeg |
| Testing | pytest, ESLint, the TypeScript compiler |
| Assistant | Claude Code, an AI coding assistant, for pair-programming and experiment runs |

### Getting playback and analysis in sync

A subtle but important requirement was that **the analysis must follow the video**. If the backend analysed the whole clip up front, the UI could show an alert *before* the person on screen had fallen, which would make the demo meaningless. So the browser keeps reporting its playback position over the WebSocket. The worker never analyses more than a few seconds ahead of it, and each result is revealed only when playback reaches that result's timestamp.

### Data

I used three public datasets, with their licences and citations recorded in a dataset catalogue:

- **CAUCAFall** (CC BY 4.0): 10 subjects, 100 videos of five fall types and five everyday activities, including tricky ones like kneeling, sitting down and picking things up.
- **URFD** (CC BY-NC-SA 4.0): 70 clips (30 falls, 40 daily activities) filmed in different rooms.
- **GMDCSA-24** (CC BY 4.0): 4 subjects and 159 clips, including deliberately lying down on a bed and exercising.

All of these are **staged falls**, mostly performed by younger adults. That limitation shapes everything below.

## The problems, and how I solved them one by one

What I learned most from was not the first model but the run of false alarms that followed it. Each one exposed a different weakness.

### 1. "It alerts when someone kneels or picks something up"

The first version trained on six CAUCAFall subjects and tuned its thresholds on a small validation split. On the held-out test subjects it reached an F1 score of 0.86, but it raised **false alarms for kneeling and for picking up an object**, and missed one forward fall.

**What I changed:**

- **Subject-wise cross-validation** instead of one small validation split. Every development video got an *out-of-fold* score from a model that had never seen that subject. I used those scores to calibrate each branch, fit the fusion and tune the thresholds. Splitting by person rather than by frame matters, because frames from the same video are nearly identical, and a random frame split leaks the answer.
- Recall rose to 1.00 (10/10 falls), but the kneel and pick-up alarms stayed. The video branch was **confidently wrong** on both, and the pose branch was too weak to overrule it.

### 2. Making the pose branch understand motion

My original pose branch summarised each window into nine hand-made features (torso angle, hip drop and so on) for a gradient-boosting model. I replaced it with:

- **A skeleton GRU over the keypoint sequence**, so it can learn *how* a body moves through a fall rather than where it ends up.
- **Person-centred crops** for the video branch. Instead of the whole room shrunk to 112 pixels, the classifier sees a smoothed square around the tracked person.
- **Hard-negative weighting**: extra training weight on "fall-like" everyday activities such as kneeling, sitting down and picking things up.

The result was satisfying: the two branches became **both strong, and wrong in different places**. Fusion weighted them almost equally, and on the held-out CAUCAFall test it caught **10/10 falls with 0 false alarms**. The kneel clip's peak score dropped from 0.98 to 0.28.

### 3. The model was learning the room, not the fall

Then I tested on URFD, a dataset the model had never seen, filmed in different rooms. **F1 dropped to 0.49.** The diagnosis was clear:

- **Person detection transferred fine.** YOLO found the person in about 80% of URFD frames.
- **The video classifier did not.** Its ROC-AUC fell from 0.97 to 0.73. It had partly learned CAUCAFall's room and lighting, not just body motion.
- **The skeleton model transferred much better**, which makes sense, because a skeleton carries no wallpaper.

My next step was to train on CAUCAFall and URFD together, and that taught me about **dataset bias**. Every URFD fall was filmed in one office, while URFD's daily activities were filmed in other rooms. A model can "succeed" by recognising the office. Joint training also brought back the kneel false alarm. So I didn't deploy that model, documented the confound, and went back to the previous version until I had something better.

### 4. "Lying down on a bed is not a fall"

The next false alarm came from someone **deliberately lying down on a bed**.

![Top row: a person deliberately lies down on a bed. Bottom row: a person falls onto the same bed. The end positions look almost identical](images/bed-vs-fall-frames.jpg)

*Top: lying down on purpose. Bottom: falling onto the same bed. The final frames are nearly identical, and the difference is in how the body got there. (GMDCSA-24, CC BY 4.0)*

My intuition was that a fall has a distinct *pattern*: fast, uncontrolled, sudden. Lying down is slow and controlled. So I made the motion signal sharper:

- **Pose at 16 fps instead of 8.** The video branch still takes 8 fps, decimated by the same rule in training and live use.
- **A One-Euro filter** on the keypoints. It removes jitter while keeping fast movement, which is exactly the trade-off a fall detector needs.
- **Explicit velocity inputs** for the hips and shoulders, and a **3-second window**, long enough to see "sit, pause, recline".
- **A third dataset, GMDCSA-24**, which includes labelled examples of lying down on a bed.

I also fixed a **deployment rule before seeing the results**: the new model could replace the old one only if it kept 10/10 falls and 0 false alarms on CAUCAFall. It passed. On the URFD test it now caught **7/10 falls instead of 2/10**, and on GMDCSA-24's held-out subject it caught **16/16 falls**.

![Peak downward hip speed: deliberate lying on a bed is consistently slow, but some real falls are just as slow](images/descent-speed.png)

The data also showed why I didn't simply add a rule like "slow means safe". Lying down on a bed is always slow, but **about one in five real falls (16 of 78 in GMDCSA-24) is just as slow**: slumping from a chair, or sliding down. In aged care, a missed fall is worse than a false alarm, so speed stays an input the model weighs, not a hard rule.

### 5. "Push-ups trigger an alert"

Exercise on the floor looks a lot like a fall to both models: a person goes down and ends up horizontal. But exercise has something a fall never has, which is **repetition**.

![Shoulder height over time: push-ups go up and down repeatedly, while a fall is one drop followed by stillness](images/repetition-signal.png)

I added an **exercise guard**. It counts how often the smoothed shoulder height changes direction (by at least 6% of body height) within the last 3.5 seconds. With three or more reversals, the event engine **holds** the alert. The key design decision is that **a hold delays an alert, it never cancels one**. If someone really falls mid-workout, the repetition stops, drops out of the window, and the alert fires straight away if the score is still high.

I chose the parameters from development data only. Three or more reversals happened in the 3 seconds before only 1 of 158 real falls. On the held-out test set, the guard removed the push-up false alarm and **did not lose or delay a single fall**. On the development set, 5 falls were alerted 0.1 to 2.7 seconds later and none were lost.

### 6. Every threshold is a trade-off, so make it visible

![Falls caught and false alarms at each alert threshold: raising the threshold removes false alarms but misses more falls](images/threshold-tradeoff.png)

The remaining false alarms score almost as high as real falls, so no threshold can separate them cleanly. Silencing all of them would mean missing more than half of the real falls. Rather than hide this, I made the threshold adjustable from the dashboard. The panel explains the trade-off, shows the tuned default, and records the threshold used in every incident's evidence text.

## Where it ended up

On the held-out test subjects, none of whom were used for training or tuning:

| Test set | Falls caught | Non-falls that alerted |
| --- | --- | --- |
| CAUCAFall (subjects 1 and 9) | 10 / 10 | 0 / 10 |
| GMDCSA-24 (subject 4) | 16 / 16 | 4 / 20 |
| URFD (unseen sequences) | 7 / 10 | 7 / 10 |
| **Combined** | **33 / 36** | **11 / 40** |

Combined F1 is **0.83**, and alerts fire a median of about 1.3 seconds after the annotated start of the fall. Pose inference takes 14–17 ms per frame on an RTX 3060, so analysis runs faster than real time.

The approaches that helped most, in order:

1. **Subject-wise cross-validation** with out-of-fold calibration. Honest numbers made every later decision possible.
2. **The skeleton sequence model.** Motion transfers across rooms better than pixels do.
3. **Two complementary branches.** Fusion works when the models make *different* mistakes.
4. **Sharper motion and more varied data.** These were the biggest gain on unseen rooms (URFD falls caught went from 2/10 to 7/10).
5. **Targeted temporal logic** (persistence, cooldown, the exercise guard). These are explainable fixes for specific failure patterns.

Some ideas didn't work: discounting frames where only one branch had evidence (it cost too much recall), and requiring a horizontal "lying posture" (some real falls never look horizontal, while picking something up sometimes does).

## How it could be made better

- **More, and more realistic, data.** This is the biggest lever. That means older adults, real care rooms, night-time and infrared footage, furniture and occlusion, wheelchairs and walking frames, and several people in view. Staged falls by younger actors are a known gap.
- **Keep one dataset fully external.** Every dataset I tuned against became less independent. A reliable estimate needs data that is never looked at during development.
- **Skeleton-first models** such as ST-GCN. They generalise across rooms better and are more privacy-friendly, because they need no stored pixels.
- **Per-site calibration.** A short supervised calibration period in each new room, so thresholds match the camera's angle and lighting.
- **Learning from staff feedback.** The acknowledge and "mark false positive" buttons already record feedback. In a real pilot, that becomes a labelled stream of exactly the hard cases.
- **Edge hardware.** Running on a small device in the facility keeps video on-site.

## How it could work in real life

A responsible path from prototype to practice would look like this:

1. **Co-design with care staff, residents and families**, including where cameras may and may not go. Bathrooms and other private spaces should be off limits for a system like this.
2. **Privacy by design.** Process video on-site, keep skeletons and short event clips rather than continuous footage, set clear retention limits, use no face recognition, and get documented consent.
3. **Integrate with existing workflows.** Route alerts to the nurse-call system or staff devices *for review*, and never automatically dispatch emergency services.
4. **Pilot in a shadow mode first.** The system runs and logs alerts, but staff aren't notified. That measures real false-alarm rates (alarm fatigue is a real risk) and missed falls, before anyone relies on it.
5. **Regulatory and ethical review.** Depending on its claims, software like this may count as a medical device. Ethics approval and governance come before any deployment.

## Limitations of the current prototype

- **Staged falls, small test sets.** There are 36 test falls in total, so the confidence intervals are wide, and none of the numbers establish real-world safety.
- **Not every test set is fully independent.** Some fixes were motivated by specific test clips. I documented this each time and chose parameters from development data only, but the honest estimate is the unseen-room result, and that is still the weakest.
- **Different rooms are still hard.** On URFD, 7 of 10 deliberate floor activities still alert.
- **Known false alarms remain:** two push-up clips, where the alert fires on the first descent before any repetition is visible, and lying down on a bed in the dark.
- **One camera and one person** are assumed. There is no multi-person reasoning.
- **Not clinically validated.** Every alert is a request for human review.

## Conclusion

GuardianEye began as a dashboard that could spot a fall, and the real project turned out to be about what is *not* a fall. Kneeling, picking things up, lying down on a bed and doing push-ups each needed a different idea: honest cross-validation, a motion-aware skeleton model, more varied data, and small, explainable pieces of temporal logic. The prototype now catches 33 of 36 held-out test falls, and the reasons for its remaining mistakes are understood. Getting it to the point where a care team could trust it is mainly a question of data, privacy and careful real-world evaluation, not model architecture. For a problem behind more than 130,000 hospitalisations of older Australians in a single year, I think that work is worth doing.

---

*GuardianEye is a portfolio prototype for decision support. It is not a medical device, is not clinically validated, and does not replace staff observation or emergency procedures. Video stills and showcase clips come from the CAUCAFall (CC BY 4.0) and GMDCSA-24 (CC BY 4.0, Alam et al., doi:10.5281/zenodo.12921216) datasets; URFD (Kwolek & Kepski, CC BY-NC-SA 4.0) was used for training and evaluation.*
