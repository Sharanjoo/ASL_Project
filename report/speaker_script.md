# Final presentation: speaking script

9 minutes of slides + 3-minute live demo. Four speakers present the slides, and a fifth runs the demo.
Timings assume about 150 words per minute. Slide numbers match `report/final_deck.pptx`.

| Speaker | Slides | Topic | Time |
|---|---|---|---|
| Sharan | 1–4 | Problem, datasets, metrics (PCK, NME) | ~2:25 |
| Rohil | 5–6 | Architecture vs baselines, our architecture | ~1:30 |
| Prajeet | 7–9 | Stress test, keypoint accuracy, refinement | ~2:10 |
| Siva | 10, 12 | Sign recognition results, takeaways | ~1:25 |
| Timothy | 11 | Live demo | 3:00 |
| All five | 13 | Team contributions, one line each | ~0:20 |

The scripted words take about 7:50 at 150 words per minute. Pauses, pointing and handoffs bring that to about 8:50, so keep handoffs quick to stay inside the 9 minutes.

---

## Sharan: problem, data and metrics (~2:25)

**Slide 1: Title (~10 s)**
> Hi, I'm Sharan, and we're Group 2. Our project is keypoint extraction for sign language recognition. I'll start with the problem; then Rohil, Prajeet and Siva cover the method and results, and Timothy will run a live demo.

**Slide 2: Domain and problem (~40 s)**
> Our domain is computer vision for accessibility: given a short video of someone signing one ASL word, predict which of 100 words it is. This is hard for three reasons. Video is high-dimensional, and the meaning sits in the hands, the mouth and the body together. Similar signs differ in small details, so one frame is often not enough. And real video is imperfect: hands get covered, motion blurs, frames drop. Our target is a model that stays accurate when the video is imperfect.

**Slide 3: Datasets and metrics (~50 s)**
> We use two datasets. WLASL100 is our sign dataset: 100 words, about 2,000 videos and 97 signers, with official train, validation and test splits. COCO-WholeBody gives us labeled body, face and hand keypoints, and we use it to train our keypoint extractor.
> For signs, we report top-1 accuracy, plus top-5 and macro-F1. The chart shows the published baselines on WLASL100: VGG-GRU at 26 percent, Pose-GRU at 46.5, Pose-TGCN at 55.4 and I3D at 65.9. Our keypoint-only model sits at 49.5, in the range of the pose-based baselines. The training setups differ, so treat this as a rough comparison. For keypoints, we use PCK and NME, which I'll explain next.

**Slide 4: How we measure keypoint accuracy (~50 s)**
> For every labeled point we measure how far the prediction is from the truth, and divide by a size, so errors are comparable across images: the person's box size on COCO, or the shoulder width on our signing videos. That's the normalized error, e.
> PCK at alpha is the share of points whose error is below alpha, so it's a hit rate, and higher is better. NME is simply the average error, so lower is better. A point the model misses counts as an error.
> Example: if the shoulders are 80 pixels wide, a wrist 6 pixels off has error 0.075, a hit at 0.1. A wrist 20 pixels off has error 0.25, a miss.
> Rohil will now show how our model differs from the baselines.

---

## Rohil: architecture (~1:30)

**Slide 5: Our architecture vs the baselines (~55 s)**
> The four baselines come from the WLASL paper. VGG-GRU and I3D learn straight from the video pixels. Pose-GRU and Pose-TGCN work on keypoints, but those keypoints come from OpenPose, a fixed, prebuilt tool: 55 body and hand points, and no mouth.
> Our model is different in three ways. First, we train our own keypoint extractor, with 73 points including the mouth, so we can measure and improve its accuracy. Second, we add a refiner that is trained on keypoints from damaged video. Third, we test every model under occlusion, blur and missing frames, not just on clean video.

**Slide 6: Our architecture (~60 s)**
> Here's the full pipeline. Stage 1 is the keypoint extractor: a ResNet-50 backbone with three deconvolution layers outputs 73 heatmaps, one per point, and the peak of each gives the point's position and a confidence score.
> Stage 2 is the temporal refiner. For each frame it looks at a window of five frames and uses a small Transformer to correct every point and re-estimate its confidence. The key point, in orange, is that we train it on keypoints from really damaged frames.
> Stage 3 classifies the word: a linear embedding, a two-layer bidirectional GRU over the 16 frames, pooling, and a final layer over the 100 words.
> At the bottom: we apply the damage to the video before Stage 1. Prajeet will explain that stress test.

---

## Prajeet: stress test and keypoint results (~2:10)

**Slide 7: Stress test and models (~40 s)**
> We damage the video in three ways: a gray square over one hand, motion blur, and frames replaced by black. Each has three severities, hitting 25, 50 or 75 percent of the frames. With clean video, that's 10 conditions, and every model gets exactly the same damage.
> We compare five setups: Stage 1 alone, simple interpolation of weak points, a refiner trained on synthetic noise, our proposed refiner trained on real damaged frames, and a raw-pixel CNN. Results are averaged over five random seeds.

**Slide 8: Keypoint accuracy vs other extractors (~55 s)**
> This answers the professor's request to measure PCK and NME against baselines. We compared our Stage 1 with two prebuilt extractors: MediaPipe, and RTMW, which we use in place of OpenPose. RTMW is much stronger than OpenPose: on COCO-WholeBody, published results give OpenPose 34 whole-body AP against RTMW's 70.
> On COCO, our Stage 1 gets 95.2 percent PCK at 0.1, close to RTMW at 96.5, which was trained on far more data. MediaPipe is far behind at 46, mostly because it misses small hands. On our hand-labeled signing frames, all three are closer: Stage 1 reaches 97.6 percent PCK at 0.2.
> VGG-GRU and I3D don't produce keypoints, and the WLASL paper doesn't report PCK or NME, so those we compare on top-1 only.

**Slide 9: Does refinement improve keypoints? (~50 s)**
> Next: does the refiner actually move keypoints closer to the truth? We damage the clip, run Stage 1, refine, and compare to the hand label from the clean frame.
> Averaged over the nine damage conditions, error drops from 0.215 to 0.101, and PCK at 0.2 rises from 78.7 to 91.9 percent. All of that gain comes from missing frames: the refiner fills them in from the neighbouring frames. Under blur and occlusion, it doesn't change the keypoints. The refiner trained on synthetic noise does nothing anywhere, so training on real damage is what matters.
> One caveat: these refiners were trained on a 680-clip subset, so the numbers may understate the main model. Siva will show what this means for recognizing signs.

---

## Siva: sign recognition and takeaways (~1:25)

**Slide 10: Sign recognition under damage (~55 s)**
> This is top-1 accuracy on the 258 test clips, clean and averaged over all damage. RTMW is the strongest extractor: 53.8 clean and 43.9 under damage. Our Stage 1 alone gets 49.5 and 36.6. MediaPipe is the weakest, and the raw-pixel CNN is below all the keypoint models.
> Adding our refiner raises Stage 1 from 36.6 to 42.2 under damage, a gain of 5.6 points that is statistically clear. Against RTMW, we're tied on the damage average, ahead with severely missing frames, 29.5 versus 23.7, and behind on clean video.
> Now Timothy will show this live.

**Slide 11: Live demo (Timothy, 3 min)**
> (Timothy switches to the Streamlit app and shows four things, about 45 seconds each:
> 1. Upload a WLASL test video and play back the version annotated with Stage 1 keypoints (Image & Video tab).
> 2. Live keypoint extraction on the webcam (Live Camera tab).
> 3. Word classification on a clean clip, with the top-5 words (Word Recognition tab).
> 4. The same clip damaged, for example severe missing frames, with the models side by side.
> Then hands back to Siva.)

**Slide 12: Takeaways and limits (~50 s)**
> To sum up. One: a keypoint extractor we trained ourselves is close to a prebuilt one trained on far more data, 95.2 versus 96.5 PCK. Two: better keypoints mean better sign recognition; both rank the extractors the same way. Three: a refiner trained on real damage repairs missing frames, cutting keypoint error roughly in half. And an open question: it also helps under blur and occlusion without moving the keypoints, and we don't yet know why.
> Limits: we trained Stage 1 once, the test set is small, and signers overlap between the official splits. Tuning the classifier lifts every model, and we didn't tune the refiner pipeline. Before questions, each of us will say what we worked on.

---

## Everyone: team contributions (~20 s)

**Slide 13: Team contributions (~20 s, each person says their own line)**
> **Sharan:** I built the Stage 1 keypoint model and the Stage 3 classifier, plus the degradation and evaluation code, the WLASL hand labels and the NPU port.
> **Rohil:** I ran the baseline comparisons, MediaPipe, RTMW and the raw-frame CNN, the five-seed robustness runs with bootstrap intervals, and the refined-keypoint PCK and NME, and I put together the slides and report.
> **Prajeet:** I prepared the data: selecting the WLASL100 subset and collecting the videos, sampling 16 frames per clip, and exploring the COCO-WholeBody annotations.
> **Siva:** I built the Stage 2 temporal refiner: the Transformer over a five-frame window, trained both on synthetic noise and on really degraded frames.
> **Timothy:** I built the Streamlit app you saw in the demo: the keypoint explorer, the word recognition tab with damage options, and live webcam prediction.
> **Siva:** Thank you, we're happy to take questions.

---

## Architecture answer everyone should know (~30 s)

> Our model has three stages. Stage 1 is a keypoint extractor we trained ourselves: a ResNet-50 with three deconvolution layers that predicts 73 points per frame, including 20 on the mouth. Stage 2 is a small Transformer that looks at five neighbouring frames and corrects each point, and we train it on keypoints from damaged video. Stage 3 is a bidirectional GRU that classifies the 16-frame sequence into one of 100 words.
> The baselines differ in two ways. VGG-GRU and I3D learn straight from pixels, with no keypoints. Pose-GRU and Pose-TGCN use keypoints from OpenPose, a fixed tool with 55 points and no mouth, and nothing repairs bad frames. Because we train the extractor, we can measure its accuracy with PCK and NME, and we test every model under occlusion, blur and missing frames.

---

## Likely questions (who answers)

- **Why not OpenPose? (Prajeet)** It's hard to install on current CUDA and much weaker than RTMW: on COCO-WholeBody, published results give OpenPose 33.8 whole-body AP and 19.8 hand AP, against 70.1 and 66.3 for RTMW. So RTMW is a tougher baseline.
- **Why only about 50 percent accuracy? (Siva)** There are 100 classes, only about 14 training clips per word, and 2 to 4 test clips per word. The published pose baselines are in the same range. A tuned classifier reaches 59.6 on clean clips.
- **Are the refined-keypoint numbers from the main model? (Prajeet)** No. The main run's refiner checkpoints weren't kept, so those numbers come from refiners trained on a 680-clip subset. They probably understate the refiner. The top-1 results are from the full run.
- **Why does the refiner help under blur and occlusion? (Siva)** We don't know. The keypoint positions on the labeled frame don't change. The re-estimated confidence scores or other frames may explain it, but that's untested.
- **How is this different from Pose-GRU? (Rohil)** We learn the extractor ourselves, with 73 points including the mouth, add a refiner for damaged frames, and test under damage.
