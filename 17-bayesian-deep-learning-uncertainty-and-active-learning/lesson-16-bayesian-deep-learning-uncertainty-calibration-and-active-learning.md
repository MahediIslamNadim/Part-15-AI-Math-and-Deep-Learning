# Lesson 16: Bayesian Deep Learning, Uncertainty Calibration ও Active Learning — AI কীভাবে বুঝে যে "আমি এটা নিশ্চিত জানি না"?

> **এক লাইনের সারসংক্ষেপ:** সাধারণ নিউরাল নেটওয়ার্ক ভুল উত্তরেও ৯৯% আত্মবিশ্বাস দেখায় (`Overconfidence`), কিন্তু `Bayesian Deep Learning`, `Temperature Scaling` এবং `MC Dropout` দিয়ে AI নিজের অনিশ্চয়তা (`Aleatoric vs Epistemic Uncertainty`) মাপতে পারে এবং `Active Learning` দিয়ে সবচেয়ে দরকারি ডেটা বেছে শিখতে পারে।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **পার্ট (Part)** | Part 15: AI Math & Deep Learning (Zero to Mastery) |
| **লেসন নম্বর** | Lesson 16 |
| **লেভেল** | Zero-Level থেকে Probabilistic ML ও Safe AI Engineering |
| **সময় লাগবে** | ৩৫–৪৫ মিনিট |
| **পূর্বশর্ত (Prerequisites)** | Lesson 03 (Loss ও Gradient Descent), Lesson 04 (Overfitting), Part 02 Lesson 07 (Bayes' Theorem) |
| **কোর কনসেপ্ট** | `Aleatoric vs Epistemic Uncertainty`, `Calibration & ECE`, `Temperature Scaling`, `MC Dropout`, `Deep Ensembles`, `Out-of-Distribution (OOD) Detection`, `Active Learning` |

---

## ১. The Hook (কৌতূহলের ঝাঁকুনি)

ধরো, তুমি একটা AI মেডিকেল মডেল বানালে যেটা বুকের এক্স-রে দেখে নিউমোনিয়া ধরতে পারে। মডেলটি ৯৫% অ্যাকুরেট! কিন্তু একদিন কেউ ভুল করে এক্স-রে ছবির বদলে একটা **বিড়ালের ছবি** আপলোড করে দিল। সাধারণ একটা Deep Learning মডেল কী করবে জানো? সে হয়তো পুরো আত্মবিশ্বাসের সাথে বলবে: **"৯৯.৪% নিশ্চিত, এর নিউমোনিয়া হয়েছে!"**

আবার ভাবো, একটা সেলফ-ড্রাইভিং গাড়ি বা স্বয়ংক্রিয় ড্রোন এমন একটা অদ্ভুত কুয়াশাচ্ছন্ন রাস্তায় পড়েছে যেটা তার ট্রেনিং ডেটায় কখনো ছিল না। একজন বুদ্ধিমান মানুষ তখন বলবে—*"আমি ঠিক নিশ্চিত নই, চলো গতি কমিয়ে সতর্ক হই!"* কিন্তু সাধারণ নিউরাল নেটওয়ার্কের Softmax আউটপুট অচেনা ডেটাতেও (Out-of-Distribution) অন্ধভাবে `0.99` কনফিডেন্স দেখায়—যাকে বলে **Silent Catastrophic Overconfidence**।

তাহলে আমরা কীভাবে AI-কে বিনয়ী বানাব—যাতে সে কেবল উত্তর দেওয়াই নয়, বরং **"আমি এটা জানি না, একজন মানুষকে ডাকো!"** বলতে পারে? আজ আমরা শিখব **Bayesian Deep Learning, Uncertainty Calibration এবং Active Learning**!

### প্রচলিত ভুল ধারণা (Common Myth vs Reality)

- **ভুল ধারণা (Myth):** *"নিউরাল নেটওয়ার্কের Softmax আউটপুট যদি `0.95` হয়, তার মানে মডেলটি সত্যি সত্যি ৯৫% নিশ্চিত।"*
- **বাস্তবতা (Reality):** `Softmax` কেবল লজিটগুলোর (Logits) আপেক্ষিক অনুপাতকে ০ থেকে ১-এর মধ্যে চ্যাপ্টা করে; এটি প্রকৃত প্রোবাবিলিটি নয়। আধুনিক ডিপ নিউরাল নেটওয়ার্কগুলো চরমভাবে **Uncalibrated (Overconfident)** হয়—যখন তারা ৯৫% আত্মবিশ্বাস দেখায়, বাস্তবে অনেক সময় মাত্র ৭০% ক্ষেত্রে সঠিক হয়!

---

## ২. ELI5 গল্প + Mentor Read-Aloud Script

### সহজ গল্পে দুই ধরনের অজানা আর পাঁচজন ডাক্তারের বোর্ড

ধরো, তুমি একজন ছাত্রকে জিজ্ঞেস করলে দুটো প্রশ্ন:
1. **"আগামীকাল ছক্কা চাললে ৬ উঠবে কি?"** — ছাত্র যতই মেধাবী হোক আর যতই বই পড়ুক, সে কখনোই ১০০% নিশ্চিত বলতে পারবে না। কারণ ছক্কার ভেতরেই প্রাকৃতিক অনিশ্চয়তা (`Randomness / Noise`) আছে। একেই বলে **Aleatoric Uncertainty** (ডেটার ভেতরের অনিবার্য অনিশ্চয়তা—বেশি ডেটা দিলেও এটি শূন্য হয় না)।
2. **"মঙ্গলগ্রহের অজানা এক পাথরে কত গ্রাম লোহা আছে?"** — ছাত্র বলল, *"আমি কখনো মঙ্গলগ্রহের পাথর দেখিনি, তাই জানি না!"* কিন্তু তাকে যদি ১০০০টি পাথরের ডেটা দেওয়া হয়, তবে সে শিখে ফেলবে। এটাই **Epistemic Uncertainty** (মডেলের অজ্ঞতা—বেশি ডেটা দিলে এটি কমে যায়!)।

এবার ধরো, তুমি একটা জটিল রোগের রিপোর্ট **১ জন ডাক্তারের** বদলে **৫ জন ভিন্ন ডাক্তারকে (`Deep Ensemble`)** দেখালে:
- যদি ৫ জন ডাক্তারই একমত হয়ে বলেন *"নিউমোনিয়া (৯০%, ৯২%, ৮৮%, ৯১%, ৮৯%)"*, তবে **Epistemic Uncertainty খুব কম**—তুমি ভরসা করতে পারো!
- কিন্তু যদি ৩ জন বলেন *"৯৫% নিউমোনিয়া"* আর ২ জন বলেন *"৯৫% একদম সুস্থ"*, তবে তাদের মতামতের গড় দেখলে বিভ্রান্ত হবে—বরং তাদের **মতামতের ব্যবধান (`Variance`)** দেখে সাথে সাথেই বুঝে যাবে যে কেসটা জটিল ও অনিশ্চিত, এখানে সিনিয়র মানুষের হস্তক্ষেপ দরকার!

আর **Active Learning** কী? ধরো তোমার কাছে ১ লাখ ফসলের পাতার ছবি আছে, কিন্তু লেবেল করার (মানুষ দিয়ে রোগ চিহ্নিত করার) বাজেট আছে মাত্র ১,০০০ ছবির। এলোমেলোভাবে ১,০০০ ছবি লেবেল না করে, মডেলটিকে বলো: *"তুমি ১ লাখ ছবির মধ্যে যে ১,০০০টি ছবি দেখে সবচেয়ে বেশি কনফিউজড (High Uncertainty), শুধু সেগুলোই বেছে দাও!"*—ফলে মাত্র ১,০০০ ছবিতেই মডেলটি ১ লাখ ছবির সমান বুদ্ধিমান হয়ে ওঠে!

### Mentor Read-Aloud Script (মেন্টরের কণ্ঠে)

> "বাস্তব দুনিয়ায় AI বানানো আর ক্লাসরুমে AI বানানোর মধ্যে সবচেয়ে বড় পার্থক্য হলো—ক্লাসরুমে আমরা শুধু অ্যাকুরেসি দেখি, কিন্তু বাস্তব দুনিয়ায় সবচেয়ে বড় প্রশ্ন হলো: 'মডেলটা যখন ভুল করবে, তখন কি সে আগে থেকেই হাত তুলে সতর্ক করতে পারবে?' একটা মডেল যেটা ৯০% অ্যাকুরেট কিন্তু নিজের ভুল ১০% চিনতে পারে, সেটি ৯৫% অ্যাকুরেট কিন্তু অন্ধভাবে আত্মবিশ্বাসী মডেলের চেয়ে হাজার গুণ বেশি নিরাপদ। আজকের লেসনে তুমি ঠিক সেই বুদ্ধিমান ও বিনয়ী AI বানানোর গণিত শিখবে।"

---

## ৩. First Principles Breakdown (মৌলিক গাণিতিক ব্যবচ্ছেদ)

### ক. Point Estimate বনাম Bayesian Weight Distribution

- **সাধারণ Neural Network:** প্রতিটি ওয়েট $w$ হলো একটিমাত্র নির্দিষ্ট সংখ্যা (যেমন $w = 2.45$)—যাকে বলে Point Estimate।
- **Bayesian Neural Network (BNN):** প্রতিটি ওয়েট $w$ হলো একটি **সম্ভাবনার বণ্টন (`Probability Distribution`, যেমন Gaussian $\mathcal{N}(\mu, \sigma^2)$)**। Bayes' Theorem অনুযায়ী ডেটা $D$ দেখার পর ওয়েটের পোস্টেরিয়র ডিস্ট্রিবিউশন:
  $$P(w \mid D) = \frac{P(D \mid w) \, P(w)}{P(D)}$$
  যদি কোনো ইনপুট $x^*$ ট্রেনিং ডেটার বাইরে (`OOD`) হয়, তবে ডিস্ট্রিবিউশন থেকে আলাদা আলাদা ওয়েট স্যাম্পল করলে মডেল ভিন্ন ভিন্ন উত্তর দেয়—ফলে আমরা সরাসরি **Predictive Variance (অনিশ্চয়তা)** মেপে ফেলতে পারি!

### খ. বাস্তবে অনিশ্চয়তা মাপার ৩টি জনপ্রিয় কৌশল

1. **Temperature Scaling (Post-Hoc Calibration):** ট্রেনিংয়ের পর Softmax-এর ভেতরে একটি মাত্র প্যারামিটার $T > 0$ (Temperature) দিয়ে লজিট $z$-কে ভাগ করা হয়:
   $$\hat{p}_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$
   $T > 1$ হলে চরম আত্মবিশ্বাস (যেমন `0.999`) শান্ত হয়ে বাস্তবসম্মত (যেমন `0.82`) হয়, অথচ মডেলের টপ-১ অ্যাকুরেসি একটুও কমে না!
2. **Monte Carlo (MC) Dropout:** সাধারণত টেস্ট করার সময় `Dropout` বন্ধ করে দেওয়া হয়। কিন্তু **MC Dropout**-এ ইনফারেন্সের সময়ও `Dropout` চালু রেখে একই ছবি $K = 20$ বার চালানো হয়! এতে প্রতিবার ভিন্ন ভিন্ন সাব-নেটওয়ার্ক উত্তর দেয়—তাদের গড় হলো ফাইনাল প্রেডিকশন, আর তাদের স্ট্যান্ডার্ড ডেভিয়েশন হলো **Epistemic Uncertainty**।
3. **Deep Ensembles:** ভিন্ন ভিন্ন র‍্যান্ডম সিড দিয়ে ৩–৫টি আলাদা মডেল ট্রেন করা। এটিই বর্তমান ইন্ডাস্ট্রিতে Uncertainty Estimation-এর গোল্ড স্ট্যান্ডার্ড।

### সিস্টেম ফ্লো ডায়াগ্রাম (Mermaid)

```mermaid
flowchart LR
    A["নতুন ইনপুট (Input Image / Sensor Data)"] --> B["Bayesian / MC Dropout / Ensemble Model (K=20 Forward Passes)"]
    B --> C["গড় প্রেডিকশন (Mean) + অনিশ্চয়তা (Variance / Entropy)"]
    C --> D{"Uncertainty কি Threshold-এর নিচে?"}
    D -->|"হ্যাঁ (High Confidence & Calibrated)"| E["স্বয়ংক্রিয় সিদ্ধান্ত (Auto-Execute)"]
    D -->|"না (High Uncertainty / OOD)"| F["Human-in-the-Loop সতর্কতা + Active Learning ডেটাসেটে যোগ"]
```

---

## ৪. Deep Math, Science & Engineering Layer

### ক. Predictive Entropy ও Expected Calibration Error (ECE)

একটি মডেলের প্রেডিকশন কতটা অনিশ্চিত তা মাপার সেরা সূত্র হলো **Shannon Predictive Entropy**:
$$H(y \mid x) = - \sum_{c=1}^{C} p_c \log_2(p_c)$$
- যদি ২টি ক্লাসে প্রেডিকশন হয় `[0.99, 0.01]`, তবে $H \approx 0.08\text{ bits}$ (খুব নিশ্চিত)।
- যদি প্রেডিকশন হয় `[0.50, 0.50]`, তবে $H = 1.00\text{ bit}$ (সর্বোচ্চ অনিশ্চয়তা!)।

আর মডেলটি কতটা ভালো **Calibrated** (অর্থাৎ ৮০% আত্মবিশ্বাস বললে সত্যি সত্যি ৮০% সময় সঠিক কি না) তা মাপা হয় **Expected Calibration Error (ECE)** দিয়ে:
$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
যেখানে $B_m$ হলো কনফিডেন্স বিন (যেমন `0.8–0.9`), $\text{acc}(B_m)$ ওই বিনের আসল অ্যাকুরেসি এবং $\text{conf}(B_m)$ ওই বিনের গড় কনফিডেন্স। আদর্শ ECE হলো `0.00`।

### খ. Runnable Python কোড: Temperature Scaling, MC Dropout ও Active Learning সিমুলেশন

কোনো ভারী লাইব্রেরি ছাড়াই পিওর Python + `math` দিয়ে পুরো বিষয়টি হাতে-কলমে দেখো:

```python
import math
import random

def softmax(logits, T=1.0):
    scaled = [z / T for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    s = sum(exps)
    return [e / s for e in exps]

def predictive_entropy(probs):
    return -sum(p * math.log2(p + 1e-12) for p in probs)

# 1. Temperature Scaling Demo (Calibrating an Overconfident Model)
raw_logits = [5.2, 1.1, 0.3]  # Overconfident raw logits
p_raw = softmax(raw_logits, T=1.0)
p_cal = softmax(raw_logits, T=2.5)  # Calibrated with Temperature T=2.5

print("Uncalibrated (T=1.0):", [round(x, 3) for x in p_raw], f"| Entropy: {predictive_entropy(p_raw):.3f} bits")
print("Calibrated   (T=2.5):", [round(x, 3) for x in p_cal], f"| Entropy: {predictive_entropy(p_cal):.3f} bits")

# 2. Simulated MC Dropout / Ensemble Variance (In-Distribution vs OOD)
def assess_uncertainty(predictions):
    mean_p = sum(predictions) / len(predictions)
    variance = sum((p - mean_p) ** 2 for p in predictions) / len(predictions)
    std = math.sqrt(variance)
    return mean_p, std

in_dist_preds = [0.91, 0.89, 0.93, 0.90, 0.92]  # Familiar X-ray
ood_preds     = [0.95, 0.12, 0.84, 0.20, 0.65]  # Unseen Cat photo!

m1, s1 = assess_uncertainty(in_dist_preds)
m2, s2 = assess_uncertainty(ood_preds)
print(f"\nFamiliar Input -> Mean: {m1:.2f}, Std (Uncertainty): {s1:.3f} -> AUTO-ACCEPT")
print(f"OOD Cat Input  -> Mean: {m2:.2f}, Std (Uncertainty): {s2:.3f} -> FLAG FOR HUMAN REVIEW!")
```

### গ. তুলনামূলক ছক (Comparison Table)

| পদ্ধতি | কম্পিউট খরচ | OOD ধরার ক্ষমতা | মূল সুবিধা | কোথায় ব্যবহার করবে? |
| :--- | :--- | :--- | :--- | :--- |
| **Temperature Scaling** | প্রায় শূন্য (১টি স্কেলার $T$) | দুর্বল (OOD ধরে না) | অ্যাকুরেসি না কমিয়ে Calibration ঠিক করে | যেকোনো প্রোডাকশন ক্লাসিফায়ার |
| **MC Dropout** | মাঝারি ($K$ বার রান) | মাঝারি | পুরোনো মডেলের আর্কিটেকচার না বদলেই চলে | রিসার্চ ও দ্রুত প্রোটোটাইপ |
| **Deep Ensembles** | বেশি ($3\text{–}5\times$ মডেল) | **অত্যন্ত শক্তিশালী** | সেরা Uncertainty ও বেশি অ্যাকুরেসি | মেডিকেল AI, ড্রোন, অটোনোমাস গাড়ি |
| **Active Learning** | লেবেলিং খরচ ৬০–৮০% কমায় | বেশি অনিশ্চিত ডেটা খোঁজে | কম খরচে দ্রুত ডেটাসেট শক্তিশালী করে | ফসলের রোগ শনাক্তকরণ, কাস্টম ডেটা |

### ঘ. Edge Cases & Failure Modes (বাস্তব ব্যর্থতার ধরন)

1. **Distribution Shift (মাঠের বাস্তবতা বদলে যাওয়া):** গ্রীষ্মকালের রোদের আলোয় ট্রেন করা কৃষি AI মডেল বর্ষার মেঘলা দিনে হঠাৎ আনক্যালিব্রেটেড হয়ে যেতে পারে। এজন্য রোলিং উইন্ডোতে নিয়মিত ECE মনিটর করতে হয়।
2. **Active Learning Outlier Trap:** কেবল সর্বোচ্চ এন্ট্রপির ডেটা নিলে অনেক সময় ব্লারি/নষ্ট ছবি (যেগুলো আসলে High Aleatoric Noise) বেছে চলে আসে! তাই শুধু Aleatoric নয়, **Epistemic Uncertainty (BALD — Bayesian Active Learning by Disagreement)** ব্যবহার করা বুদ্ধিমানের কাজ।
3. **Edge (`ESP`) সীমাবদ্ধতা:** একটা ছোট `ESP` চিপে ৫টি মডেলের এনসেম্বল চালানো সম্ভব নয়। সেখানে **Temperature Scaling** + একটি হালকা **Mahalanobis/Distance OOD Check** চালালে মাত্র কয়েক কিলোবাইট RAM-এ সেফটি গার্ড পাওয়া যায়।

---

## ৫. Game Theory & World Lens (গেম থিওরি ও বাস্তব দুনিয়ার দৃষ্টিভঙ্গি)

| কনসেপ্ট | গেম থিওরি / কৌশলগত লেন্স | বাস্তব দুনিয়ার প্রয়োগ |
| :--- | :--- | :--- |
| **Calibration (Proper Scoring Rules)** | **Incentive Compatibility:** এমন স্কোরিং নিয়ম (যেমন Brier Score / Log Loss) যাতে সত্যিকারের সম্ভাবনা বললেই কেবল সর্বোচ্চ পয়েন্ট মেলে—অতিরিক্ত আত্মবিশ্বাসে বড় জরিমানা! | আবহাওয়ার পূর্বাভাস ও সুপার-ফোরকাস্টিংয়ে ক্যালিব্রেটেড প্রোবাবিলিটি ব্যবহার। |
| **Epistemic vs Aleatoric** | **Value of Information (VoI):** যেখানে অজ্ঞতা (`Epistemic`) বেশি, সেখানে গবেষণা/তথ্য সংগ্রহে বিনিয়োগ করলে সর্বোচ্চ রিটার্ন মেলে; কিন্তু প্রকৃতির এলোমেলোতায় (`Aleatoric`) বাড়তি খরচ বৃথা। | স্টার্টআপ ও বিনিয়োগে যে ঝুঁকি পরীক্ষা করে কমানো যায় (Epistemic) তাতে MVP করা, আর বাজারের অনিবার্য ঝুঁকিতে (Aleatoric) হেজিং/বীমা করা। |
| **Human-in-the-Loop Abstention** | **Selective Classification:** ভুল সিদ্ধান্তের খরচ ($C_{\text{error}}$) যদি মানুষের রিভিউ খরচের ($C_{\text{human}}$) চেয়ে অনেক বেশি হয়, তবে অনিশ্চিত হলেই কাজটা মানুষকে হস্তান্তর করা অপটিমাল। | ব্যাংক ফ্রড ডিটেকশন, মেডিকেল ডায়াগনোসিস এবং স্বয়ংক্রিয় ড্রোন কন্ট্রোল। |

---

## ৬. Ethical & Moral Anchor (ধার্মিকতা ও নৈতিকতার ভিত্তি)

- **বিনয় ও "আমি জানি না" বলার সাহস (Intellectual Humility):** ইসলামি জ্ঞানতত্ত্বে ইমাম মালিক (রহ.)-এর বিখ্যাত শিক্ষা হলো—*"আমি জানি না" বলা জ্ঞানের অর্ধেক।* যে AI বা মানুষ না জেনেও ৯৯% আত্মবিশ্বাস নিয়ে ফতোয়া বা সিদ্ধান্ত দেয়, সে সমাজের জন্য বিপজ্জনক। একজন নৈতিক AI ইঞ্জিনিয়ারের দায়িত্ব হলো মডেলকে নিজের সীমা চেনানো (`Calibration & Abstention`)।
- **জীবন রক্ষার আমানত:** স্বাস্থ্যসেবা, কৃষি বা নিরাপত্তায় আনক্যালিব্রেটেড AI বসিয়ে দেওয়া দায়িত্বহীনতা। মানুষের চূড়ান্ত তদারকি (`Human-in-the-Loop`) রাখা আমাদের নৈতিক কর্তব্য।

---

## ৭. Ultra-Creativity & Cross-Domain Synthesis

1. **ড্রোন ও রোবোটিক্স সংযোগ (Part 10 ও Part 11):** কালম্যান ফিল্টার (`Kalman Filter`) আসলে একটি ক্লাসিক **Bayesian Filter**! ড্রোন যখন GPS সিগন্যাল হারায়, তখন তার পজিশনের `Covariance (Uncertainty)` বেড়ে যায়—এবং ফ্লাইট কন্ট্রোলার তা দেখেই Optical Flow বা নিরাপদ ল্যান্ডিং মোডে সুইচ করে।
2. **মানব মস্তিষ্ক (Predictive Coding):** নিউরোসায়েন্স বলছে মানুষের মস্তিষ্ক নিজেই একটি Bayesian যন্ত্র—অন্ধকার ঘরে হাঁটার সময় চোখের ডেটার অনিশ্চয়তা (`Aleatoric`) বেশি বলে আমরা হাত দিয়ে দেয়াল ছুঁয়ে (তথ্য বাড়িয়ে) হাঁটি!
3. **LLM Hallucination প্রতিরোধ:** আধুনিক AI গবেষণায় LLM-এর হ্যালুসিনেশন কমাতে `Semantic Entropy` ব্যবহার করা হচ্ছে—একই প্রশ্ন LLM-কে ৫ বার করে দেখো যদি ৫ বার ৫ রকম অর্থের উত্তর দেয়, তবে বুঝবে LLM-টি আসলে জানে না এবং বানিয়ে বলছে!

---

## ৮. Build-from-Scratch Challenge + ৳০ Home Experiment + Feynman Test

### ৳০ হোম এক্সপেরিমেন্ট: নিজের "Calibration Test" (তুমি কতটা Overconfident?)

**উপকরণ:** কাগজ ও কলম। খরচ: **৳০**।

**ধাপসমূহ:**
1. খাতায় ১০টি সাধারণ জ্ঞানের প্রশ্ন নাও (যেমন: *"পৃথিবী থেকে চাঁদের দূরত্ব কত কিলোমিটার?"*, *"বাংলাদেশের সবচেয়ে গভীর নদীর নাম কী?"*)।
2. প্রতিটি প্রশ্নের উত্তর লেখার সাথে সাথে পাশে লেখো তুমি কত `%` নিশ্চিত (`৫০%`, `৭০%`, `৯০%`, `১০০%`)।
3. এবার আসল উত্তর মিলিয়ে দেখো: যে প্রশ্নগুলোতে তুমি `৯০%` নিশ্চিত লিখেছিলে, সেগুলোর মধ্যে কয়টি সত্যিই সঠিক হয়েছে?
4. **পর্যবেক্ষণ:** অধিকাংশ মানুষ `৯০%` আত্মবিশ্বাস দেখিয়ে মাত্র `৬০–৭০%` ক্ষেত্রে সঠিক হয়—ঠিক একটি **Uncalibrated Neural Network**-এর মতো! নিজের ভুলের ব্যবধান মেপে নেওয়াই হলো **Calibration**!

### মিনি প্রজেক্ট চ্যালেঞ্জ (Coding)
1. ওপরের Python কোডে `T = 0.5`, `T = 1.0`, `T = 2.0`, `T = 5.0` বসিয়ে দেখো কীভাবে Temperature বাড়ালে Softmax ডিস্ট্রিবিউশন সমতল হয় এবং Shannon Entropy বাড়ে।
2. একটি ছোট Active Learning লুপ লেখো যেখানে ১০টি আনলেবেলড ডেটার মধ্যে যার Predictive Entropy সবচেয়ে বেশি, প্রোগ্রামটি সেটিকে প্রথমে বেছে নেবে।

### Feynman Test (নিজেকে পরীক্ষা করো)
একজন বন্ধুকে ১ মিনিটে সহজ ভাষায় বোঝাও:
> *"Aleatoric আর Epistemic Uncertainty-এর মধ্যে পার্থক্য কী, আর Active Learning কীভাবে ১০ গুণ কম খরচে ভালো AI বানাতে সাহায্য করে?"*

---

## ৯. Self-Check Questions (নিজেকে যাচাই করো)

1. একটি সাধারণ নিউরাল নেটওয়ার্কের Softmax আউটপুট `0.98` হলেও কেন আমরা সেটিকে চোখ বন্ধ করে ৯৮% নিশ্চিত ধরতে পারি না?
2. ছক্কা চালার অনিশ্চয়তা এবং অদেখা মঙ্গলগ্রহের পাথরের ওজন না জানা—কোনটি `Aleatoric` এবং কোনটি `Epistemic` Uncertainty?
3. **Temperature Scaling** ($T > 1$) প্রয়োগ করলে কি মডেলের Top-1 Accuracy বদলে যায়? কেন?
4. **MC Dropout** কীভাবে আলাদা ৫টি মডেল ট্রেন না করেই একটি মডেল থেকে Epistemic Uncertainty বের করে?
5. **Active Learning** কখন এবং কেন ব্যবহার করা হয়?

<details>
<summary>উত্তর দেখতে ক্লিক করো</summary>

1. কারণ ডিপ নিউরাল নেটওয়ার্কগুলো প্রায়ই **Overconfident (Uncalibrated)** হয় এবং Out-of-Distribution (অচেনা) ইনপুটেও খুব বড় Softmax মান দেয়।
2. ছক্কা চালার অনিশ্চয়তা হলো **Aleatoric Uncertainty** (প্রাকৃতিক র‍্যান্ডমনেস, বেশি ডেটায় কমে না), আর অদেখা পাথরের ওজন না জানা হলো **Epistemic Uncertainty** (অজ্ঞতা, বেশি ডেটা দিলে কমে)।
3. না, Top-1 Accuracy বদলায় না। কারণ ধনাত্মক সংখ্যা $T$ দিয়ে সব লজিটকে ভাগ করলে তাদের বড়-ছোট ক্রম (`Argmax`) অপরিবর্তিত থাকে, শুধু প্রোবাবিলিটির তীক্ষ্ণতা শান্ত হয়।
4. ইনফারেন্সের সময়ও `Dropout` চালু রেখে একই ইনপুট $K$ বার চালালে প্রতিবার ভিন্ন ভিন্ন নিউরন বন্ধ থাকে—ফলে $K$টি আলাদা সাব-মডেলের মতো প্রেডিকশন পাওয়া যায় এবং তাদের Variance থেকে অনিশ্চয়তা মাপা যায়।
5. যখন প্রচুর আনলেবেলড ডেটা থাকে কিন্তু মানুষ দিয়ে লেবেল করার খরচ/সময় সীমিত, তখন মডেল যেসব ডেটায় সবচেয়ে বেশি অনিশ্চিত সেগুলো বেছে লেবেল করে দ্রুত অ্যাকুরেসি বাড়াতে Active Learning ব্যবহৃত হয়।

</details>

---

## ১০. Mastery Checklist ও Navigation

### Mastery Checklist
- [ ] আমি **Aleatoric** এবং **Epistemic Uncertainty**-এর পার্থক্য স্পষ্টভাবে ব্যাখ্যা করতে পারি।
- [ ] আমি জানি কেন সাধারণ Softmax **Uncalibrated** হয় এবং কীভাবে **Temperature Scaling** ও **ECE** কাজ করে।
- [ ] আমি **MC Dropout** ও **Deep Ensembles** দিয়ে Out-of-Distribution (OOD) ডেটা শনাক্ত করতে পারি।
- [ ] আমি **Active Learning**-এর মাধ্যমে কম ডেটায় শক্তিশালী মডেল তৈরির কৌশল জানি।
- [ ] আমি ৳০ Calibration এক্সপেরিমেন্ট ও Feynman Test সম্পন্ন করেছি।

### Navigation

| পূর্ববর্তী লেসন | বর্তমান লেসন | মাস্টার ইনডেক্স |
| :--- | :--- | :--- |
| [Lesson 15: Federated Learning, Differential Privacy ও AI Red-Teaming](../16-federated-learning-differential-privacy-and-mechanistic-evals/lesson-15-federated-learning-differential-privacy-and-ai-red-teaming.md) | **Lesson 16: Bayesian Deep Learning, Uncertainty ও Active Learning** | [Part-00 Master Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) |
