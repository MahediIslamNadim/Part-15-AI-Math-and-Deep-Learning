# Lesson 20: Evolutionary Algorithms, Genetic Algorithms ও Gradient-Free AI — যখন Derivative বা Gradient বের করা যায় না, তখন প্রকৃতির বিবর্তনের নিয়মে AI কীভাবে রোবট ও অ্যান্টেনা ডিজাইন করে?

> **এক লাইনের মূল কথা:** এই অধ্যায় শেষ করলে তুমি বুঝতে পারবে কীভাবে `Gradient Descent` যেখানে স্থানীয় চূড়ায় (`Local Optimum`) আটকে পড়ে বা `Derivative` হিসাব করাই অসম্ভব, সেখানে `Genetic Algorithm` (`Selection`, `Crossover`, `Mutation`) ও `Evolutionary Strategies` ব্যবহার করে `Black-Box` জটিল সমস্যার বৈশ্বিক সমাধান (`Global Optimum`) খুঁজে বের করা হয়।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **Repo Part** | `Part-15-AI-Math-and-Deep-Learning` |
| **Difficulty Tier** | `Level 0: Kids -> Level 3: Engineer / PhD+` |
| **আনুমানিক সময়** | `৫০ মিনিট পড়া + ৯০ মিনিট Build Challenge` |
| **পূর্বশর্ত (Prerequisites)** | [Lesson 03: Loss ও Gradient Descent](../04-training-and-optimization/lesson-03-loss-gradient-descent-and-how-ai-fixes-mistakes.md), [Lesson 05: Reinforcement Learning ও AI Agents](../06-reinforcement-learning-and-agents/lesson-05-reinforcement-learning-rewards-and-ai-agents.md) |
| **সংশ্লিষ্ট অন্যান্য Part** | `Part-02-Thinking-Logic-Math`, `Part-10-Robotics-Mechanics-Control`, `Part-18-Ultra-Creativity-Research` |
| **Audio / Visual লিংক** | [Lesson 20 Audio Script](./lesson-20-audio-script.txt) |

## ১. The Hook (বাস্তব ধাঁধা বা কৌতূহলের প্রশ্ন)

* **দৃশ্যপট / প্রশ্ন:** ২০০৬ সালে `NASA` মহাকাশে পাঠানোর জন্য একটি অদ্ভুত পেঁচানো কাগজের ক্লিপের মতো অ্যান্টেনা তৈরি করেছিল—যার ডিজাইন কোনো মানুষের মাথায় কখনোই আসেনি! সেটি বানিয়েছিল একটি **Evolutionary Algorithm**। আমরা আগের অধ্যায়ে শিখেছি `Deep Learning` চলে `Gradient Descent` দিয়ে—অর্থাৎ ঢাল মেপে নিচে নামা। কিন্তু ধরো তোমাকে এমন একটি ড্রোন প্রপেলার, রোবটের হাঁটার ভঙ্গি বা হার্ডওয়্যার সার্কিট ডিজাইন করতে হবে যার কোনো গাণিতিক `Derivative` ($\frac{dy}{dx}$) বের করাই সম্ভব নয়, অথবা যার পাহাড়ে শত শত ভুয়া ছোট চূড়া (`Local Optima`) আছে! তখন `AI` কীভাবে অন্ধকারে পথ খুঁজবে?
* **প্রচলিত ভুল ধারণা (Common Myth):** অনেকেই মনে করেন, *"Evolutionary বা Genetic Algorithm মানেই অন্ধভাবে এলোমেলো চেষ্টা (`Random Guessing`) করা!"* মোটেই না! র‍্যান্ডম গেসিং-এ কোনো স্মৃতি নেই; কিন্তু `Genetic Algorithm` প্রতিটি প্রজন্মের (`Generation`) সেরা সমাধানগুলোর ভালো বৈশিষ্ট্য (`Genes`) জোড়া লাগিয়ে (`Crossover`) এবং সামান্য নতুনত্ব (`Mutation`) যোগ করে কোটি কোটি সম্ভাবনার মধ্য থেকে মাত্র কয়েক ডজন প্রজন্মে সেরা ডিজাইনে পৌঁছে যায়!

## ২. ELI5 ও Read-Aloud Layer (৫ বছরের শিশু ও একদম নতুনদের জন্য)

* **সহজ গল্প / উপমা (Analogy):** মনে করো একজন কৃষক সবচেয়ে মিষ্টি ও বড় আম ফলাতে চান, কিন্তু তার কাছে কোনো ল্যাবরেটরি নেই। তিনি কী করবেন? প্রথম বছর তিনি বাগানের ২০টি ভিন্ন আম গাছের ফল চেখে দেখবেন (`Fitness Evaluation`)। যে ৫টি গাছের আম সবচেয়ে বড় ও মিষ্টি, শুধু সেই ৫টি গাছের আঁটি তিনি বেছে নেবেন (`Selection`)। পরের বছর সেই সেরা গাছগুলোর পরাগায়ন করে নতুন ২০টি চারা লাগাবেন (`Crossover`)—আর প্রকৃতির নিয়মে কিছু চারার মধ্যে সামান্য নতুন গুণ চলে আসবে (`Mutation`)। মাত্র ১০–২০ প্রজন্ম পরেই তিনি এমন অসাধারণ আম পাবেন যা শুরুতে বাগানে ছিলই না! `Genetic Algorithm` ঠিক এইভাবেই কম্পিউটারের ভেতর ডিজিটাল ফসল বা ডিজাইন চাষ করে!
* **Mentor / Parent Read-Aloud Script:**
  > "তুমি যদি চোখ বেঁধে একটা অন্ধকার পাহাড়ি এলাকায় সবচেয়ে উঁচু চূড়া খুঁজতে চাও, তবে একা হাঁটলে তুমি হয়তো পাশের ছোট্ট টিলায় উঠেই থেমে যাবে। কিন্তু যদি তোমার ২০ জন বন্ধু পুরো এলাকায় ছড়িয়ে পড়ে এবং প্রতি মিনিটে সবচেয়ে উঁচুতে থাকা বন্ধুদের কাছে বাকিরা ছুটে যায়, তবে কি আসল এভারেস্ট খুঁজে পাওয়া সহজ হবে না?"

## ৩. First Principles Breakdown (গোড়া থেকে যুক্তি ও মূল কাঠামো)

1. **মৌলিক নিয়ম ১ (Population-Based Exploration বনাম Single-Point Gradient):** `Gradient Descent` হলো একজন মাত্র পর্বতারোহী—সে শুধু নিজের পায়ের নিচের ঢাল দেখে, তাই পাশের ছোট টিলায় (`Local Maximum`) উঠলেই আটকে যায়। আর `Evolutionary Algorithm` হলো একদল (`Population`) অনুসন্ধানকারী, যারা একই সাথে পুরো সার্চ স্পেসের অনেক জায়গা পরীক্ষা করে।
2. **মৌলিক নিয়ম ২ (বিবর্তনের ৪টি স্তম্ভ):**
   * **Encoding (Chromosome/Genome):** প্রতিটি সম্ভাব্য সমাধানকে সংখ্যার তালিকা (যেমন ড্রোনের `[P, I, D]` গেইন বা অ্যান্টেনার কোণ) হিসেবে লেখা।
   * **Fitness Function:** প্রতিটি সমাধান বাস্তবে কতটা ভালো তা একটি স্কোর দিয়ে মাপা (কোনো `Derivative` লাগে না—শুধু সিমুলেশন বা বাস্তব টেস্টের ফলাফলই যথেষ্ট!)।
   * **Selection & Elitism:** সবচেয়ে বেশি স্কোর পাওয়া সেরা সমাধানগুলোকে পরের প্রজন্মের বাবা-মা হিসেবে বেছে নেওয়া (এবং সেরা ১–২টিকে অবিকৃত রাখা যাতে সেরা ফলাফল হারিয়ে না যায়)।
   * **Crossover & Mutation:** দুজন সেরা বাবা-মায়ের জিন মিশিয়ে সন্তান বানানো (`Exploitation`) এবং সামান্য এলোমেলো পরিবর্তন (`Mutation`) দিয়ে নতুন অজানা এলাকা খোঁজা (`Exploration`)।
3. **কারণ ও ফলাফল (Exploration vs Exploitation Trade-off):** `Mutation` খুব বেশি হলে সার্চ বিশৃঙ্খল হয়ে পড়ে (র‍্যান্ডম ওয়াক); আর `Mutation` শূন্য হলে পুরো পপুলেশন দ্রুত একই বিন্দুতে জড়ো হয়ে বৈচিত্র্য হারায় (`Premature Convergence`)। আধুনিক **CMA-ES** (Covariance Matrix Adaptation Evolution Strategy) স্বয়ংক্রিয়ভাবে এই `Mutation` স্টেপের আকার ও দিক মানিয়ে নেয়!

```mermaid
flowchart LR
    A["প্রাথমিক জনসংখ্যা (Random Population)"] --> B["Fitness Evaluation (প্রতিটির স্কোর মাপা)"]
    B --> C["Selection ও Elitism (সেরা সমাধান বাছাই)"]
    C --> D["Crossover (দুটি সেরার জিন মেশানো)"]
    D --> E["Mutation (সামান্য এলোমেলো পরিবর্তন)"]
    E --> F{"লক্ষ্য অর্জিত বা শেষ প্রজন্ম?"}
    F -->|"না"| B
    F -->|"হ্যাঁ"| G["Global Optimum ডিজাইন"]
```

## ৪. Deep Math, Science & Engineering Layer (গভীর তত্ত্ব — PhD+ মানদণ্ড)

* **মূল সমীকরণ / সূত্র:**
  ১. **Black-Box Optimization সমস্যা:** এমন $x^*$ খোঁজা যেন $f(x)$ সর্বোচ্চ হয়, যেখানে $\nabla f(x)$ অজানা বা অবিচ্ছিন্ন:
  $$x^* = \arg\max_{x \in \mathcal{X}} f(x)$$
  ২. **Arithmetic Crossover ও Gaussian Mutation:** দুটি প্যারেন্ট ভেক্টর $x^{(1)}, x^{(2)}$ থেকে সন্তান $x_{\text{child}}$ তৈরি:
  $$x_{\text{child}} = \alpha x^{(1)} + (1-\alpha) x^{(2)} + \mathcal{N}(0, \sigma^2 I)$$
  ৩. **Natural Evolution Strategies (NES) গ্র্যাডিয়েন্ট অনুমান:** ডেরিভেটিভ না থাকলেও পপুলেশনের ফিটনেস দেখে গড়ের দিক অনুমান করা যায়:
  $$\nabla_\theta \mathbb{E}_{x \sim p_\theta}[f(x)] \approx \frac{1}{N \sigma} \sum_{i=1}^{N} f(\theta + \sigma \epsilon_i) \cdot \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, I)$$

* **কোড / সিমুলেশন (Python — `Genetic Algorithm` বনাম `Local Gradient Ascent`):**
  নিচের Python কোডটি একটি উঁচু-নিচু বহু-চূড়া ফাংশন $f(x) = 0.8x + 2.5\sin(x) + 1.5\cos(2.5x)$-এ (`x` এর মান `0` থেকে `10`) দেখায় যে সাধারণ `Gradient Ascent` `x = 0.5` থেকে শুরু করেই ছোট টিলায় (`x = 0.3914, Fitness = 2.1042`) আটকে পড়ে—অথচ `Genetic Algorithm` মাত্র ২০ প্রজন্মেই আসল বৈশ্বিক চূড়া (`x = 7.6750, Fitness = 10.0152`) খুঁজে বের করে!

```python
import math
import random

def fitness(x):
    return 0.8 * x + 2.5 * math.sin(x) + 1.5 * math.cos(2.5 * x)

# 1. Naive Gradient Ascent starting at x = 0.5 (gets stuck in local peak!)
gx, eps = 0.5, 1e-4
for _ in range(200):
    grad = (fitness(gx + eps) - fitness(gx - eps)) / (2 * eps)
    gx = max(0.0, min(10.0, gx + 0.05 * grad))

# 2. Genetic Algorithm (deterministic seed=42)
rng = random.Random(42)
pop_size = 20
pop = [rng.uniform(0.0, 10.0) for _ in range(pop_size)]

print("=== Genetic Algorithm (Evolutionary Search) vs Local Gradient Ascent ===")
print("Target: Maximize rugged landscape f(x) = 0.8x + 2.5sin(x) + 1.5cos(2.5x) on [0, 10]\n")
print("Gen | Best x  | Best Fitness | Avg Fitness")
print("----+---------+--------------+------------")
for gen in range(1, 21):
    scored = sorted([(fitness(x), x) for x in pop], reverse=True)
    best_f, best_x = scored[0]
    avg_f = sum(s[0] for s in scored) / pop_size
    if gen in (1, 5, 10, 15, 20):
        print(f"{gen:3d} | {best_x:7.4f} | {best_f:12.4f} | {avg_f:11.4f}")
    elites = [x for _, x in scored[:6]]
    new_pop = elites[:2]  # Elitism
    while len(new_pop) < pop_size:
        p1, p2 = rng.choice(elites), rng.choice(elites)
        child = max(0.0, min(10.0, 0.5 * (p1 + p2) + rng.gauss(0.0, 0.35)))
        new_pop.append(child)
    pop = new_pop

final_f, final_x = max((fitness(x), x) for x in pop)
print(f"\nNaive Gradient Ascent (start x=0.50): Trapped at x = {gx:.4f}, Fitness = {fitness(gx):.4f}")
print(f"Genetic Algorithm (20 Generations)  : Found   x = {final_x:.4f}, Fitness = {final_f:.4f}")
```

**যাচাইকৃত আউটপুট (Verified Output):**
```text
=== Genetic Algorithm (Evolutionary Search) vs Local Gradient Ascent ===
Target: Maximize rugged landscape f(x) = 0.8x + 2.5sin(x) + 1.5cos(2.5x) on [0, 10]

Gen | Best x  | Best Fitness | Avg Fitness
----+---------+--------------+------------
  1 |  7.3647 |       9.4570 |      4.1355
  5 |  7.6714 |      10.0151 |      9.4679
 10 |  7.6750 |      10.0152 |      9.4885
 15 |  7.6750 |      10.0152 |      9.5468
 20 |  7.6750 |      10.0152 |      9.6160

Naive Gradient Ascent (start x=0.50): Trapped at x = 0.3914, Fitness = 2.1042
Genetic Algorithm (20 Generations)  : Found   x = 7.6750, Fitness = 10.0152
```

* **তুলনামূলক টেবিল (Optimization Methods Comparison):**

| পদ্ধতি | Derivative লাগে? | Local Optimum এড়ানোর ক্ষমতা | প্যারামিটার সংখ্যা (Scale) | সেরা ব্যবহার |
| :--- | :--- | :--- | :--- | :--- |
| **Gradient Descent / Adam** | হ্যাঁ (বাধ্যতামূলক) | মাঝারি | কোটি কোটি (LLMs) | Deep Neural Networks |
| **Genetic Algorithm (GA)** | না (Black-Box) | খুব ভালো | ১০ থেকে ১০,০০০ | হার্ডওয়্যার, অ্যান্টেনা, শিডিউলিং, PID টিউনিং |
| **CMA-ES** | না (Black-Box) | অসাধারণ (Continuous) | ২ থেকে ~১,০০০ | রোবট কন্ট্রোল ও ফিজিক্স সিমুলেশন |
| **Bayesian Optimization** | না | খুব ভালো | ১ থেকে ~২০ | ব্যয়বহুল হাইপারপ্যারামিটার টিউনিং |

* **Edge Cases ও Failure Modes:**
  1. **Specification Gaming (Reward Hacking):** বিবর্তন অ্যালগরিদম অত্যন্ত "চালাক"—যদি তুমি ফিটনেস ফাংশনে বলো "রোবট যেন সবচেয়ে দ্রুত পড়ে না গিয়ে এগোয়", তবে সে হাঁটার বদলে বিশাল লম্বা হয়ে সামনে উপুড় হয়ে গড়িয়ে যেতে পারে!
  2. **Sample Inefficiency:** লক্ষ কোটি প্যারামিটারের LLM ট্রেন করতে `GA` অনেক ধীর; সেখানে `Backpropagation` হাজার গুণ দ্রুত। তাই স্মার্ট ইঞ্জিনিয়াররা হাইপারপ্যারামিটার বা আর্কিটেকচার খুঁজতে (`NAS`) `Evolution` এবং ওয়েট ট্রেন করতে `Gradient` ব্যবহার করেন।

## ৫. Game Theory & World Lens (কৌশলগত বিশ্লেষণ ও বাস্তব দুনিয়া)

| Game Theory উপাদান | এই অধ্যায়ের সাথে বাস্তব সংযোগ |
| :--- | :--- |
| **Players & Incentives** | বাজারে শত শত স্টার্টআপ একেকটি "জিনোম"-এর মতো নতুন আইডিয়া পরীক্ষা করে; গ্রাহকের চাহিদাই হলো `Fitness Function`। |
| **Dominant Strategy** | **Elitism + Controlled Mutation (Barbell Strategy):** নিজের প্রতিষ্ঠিত সফল মডেল (`Elites`) ধরে রেখেই আয়ের ১০–২০% নতুন পরীক্ষা-নিরীক্ষায় (`Mutation`) বিনিয়োগ করা। |
| **Red-Ocean / Exploitation Trap** | কোনো কোম্পানি যদি `Mutation` ০ করে দেয় (যেমন Nokia বা Kodak করেছিল), তবে বাজার বদলালেই তারা `Local Optimum`-এ আটকে বিলুপ্ত হয়ে যায়। |
| **Second-Order Effects** | `Evolutionary Design` মানুষের চিন্তার সীমা (`Cognitive Bias`) ভেঙে এমন সব অ্যারোডাইনামিক ও ইলেকট্রনিক ডিজাইন আবিষ্কার করে যা মানুষের কল্পনার বাইরে। |

## ৬. Ethical & Moral Anchor (ধার্মিকতা, নৈতিকতা ও চরিত্রের ভিত্তি)

* **সৃষ্টিতত্ত্ব ও বিনয়:** প্রকৃতির প্রতিটি জীবের অভিযোজন ক্ষমতা এবং বৈচিত্র্য আমাদের শেখায় যে একঘেয়েমি নয়, বরং সুষম বৈচিত্র্য ও ধৈর্যশীল উন্নতিই টিকে থাকার মূলমন্ত্র।
* **নৈতিক সীমারেখা (Red Lines):** `Evolutionary AI` দিয়ে কখনোই মানুষের ক্ষতি করে এমন জৈব-অস্ত্র বা ম্যালওয়্যার (`Polymorphic Malware` যা অ্যান্টিভাইরাস ফাঁকি দিতে নিজেকে বদলায়) তৈরি করা কঠোরভাবে নিষিদ্ধ ও অনৈতিক।
* **আত্মমূল্যায়ন প্রশ্ন:** আমি কি আমার জীবনে একই ভুল বারবার করছি, নাকি প্রতিটি ব্যর্থতাকে `Fitness Feedback` হিসেবে নিয়ে পরের প্রচেষ্টায় নিজেকে আরও উন্নত করছি?

## ৭. Ultra-Creativity & Cross-Domain Synthesis (জিনিয়াস সংযোগ)

* **Cross-Domain সংযোগ (`ESP` অটো-টিউনিং + কৃষি):**
  * **নিজের `ESP` রোবটের অটো `PID` টিউনার:** একটি লাইন-ফলোয়ার বা ব্যালান্সিং `ESP` রোবটের `[Kp, Ki, Kd]` হাতে টিউন করতে ঘণ্টা লেগে যায়। তুমি যদি সিমুলেটরে বা ছোট `Genetic Algorithm` দিয়ে ২০টি `[Kp, Ki, Kd]` কম্বিনেশন টেস্ট করে কম এররওয়ালাগুলো বেছে নাও, তবে মাত্র ১৫ মিনিটেই রোবট নিজেই নিজের সেরা `PID` খুঁজে নেবে!
  * **স্মার্ট ফার্মিং-এ ফসল পরিকল্পনা:** সীমিত জমি, পানি ও সূর্যালোকে কোন ফসলের সাথে কোন ফসল (`Intercropping`) লাগালে সর্বোচ্চ পুষ্টি ও লাভ হবে—তা `Genetic Algorithm` দিয়ে চমৎকারভাবে অপটিমাইজ করা যায়।
* **"What If?" চ্যালেঞ্জ:** ধরো তোমাকে এমন একটি কাগজের বিমান বানাতে হবে যা সবচেয়ে দূরে উড়বে। তুমি কীভাবে খাতা-কলমে কোনো কম্পিউটার ছাড়াই বন্ধুদের নিয়ে ৫ প্রজন্মের একটি বাস্তব `Genetic Algorithm` চালিয়ে সেরা কাগজের বিমানটি আবিষ্কার করবে?

## ৮. Build-from-Scratch Challenge (হাতেকলমে প্রমাণ)

1. **Level 0–1 (৳০ ঘরোয়া এক্সপেরিমেন্ট ও Feynman Test):**
   * **৳০ কাগজের বিমান বিবর্তন ল্যাব:** ৫টি সামান্য ভিন্ন ভাঁজের কাগজের বিমান বানাও এবং ওড়াও (`Fitness` = কত দূর গেল)। সবচেয়ে দূরে যাওয়া ২টি বিমান বেছে নেও (`Selection`), তাদের দুটির ভাঁজের বৈশিষ্ট্য মিশিয়ে (`Crossover`) এবং ডানার কোণ সামান্য বদলে (`Mutation`) নতুন ৫টি বিমান বানাও। ৩ প্রজন্ম পরে দেখো প্রথম প্রজন্মের চেয়ে কত দূর উড়ছে!
   * **Feynman Test:** আম বাগানের গল্প দিয়ে একজন নতুন শিক্ষার্থীকে `Selection`, `Crossover` ও `Mutation` বোঝাও।
2. **Level 2–3 (Builder / Engineer):**
   * উপরের Python কোডে `Mutation` স্ট্যান্ডার্ড ডেভিয়েশন `0.35`-এর বদলে `0.01` এবং `3.0` বসিয়ে দেখো ফলাফলে কী পরিবর্তন হয় (কখন `Premature Convergence` হয় আর কখন অস্থির হয়?)।
3. **PhD+ (Research & Invention):**
   * `CMA-ES` এবং `NSGA-II` (Multi-Objective Pareto Front Optimization) ব্যবহার করে একটি ড্রোন ফ্রেমের ওজন কমানো ও দৃঢ়তা বাড়ানোর দ্বৈত-লক্ষ্য অপটিমাইজার ডিজাইন করো।

## ৯. নিজেকে যাচাই করো (Self-Check Questions)

**প্রশ্ন ১:** আমাদের সিমুলেশনে `Gradient Ascent` কেন `Fitness = 2.1042`-এ আটকে গেল, অথচ `Genetic Algorithm` `10.0152` খুঁজে পেল?
<details>
<summary>উত্তর দেখতে ক্লিক করো</summary>

কারণ `Gradient Ascent` শুধু একটি বিন্দু (`x = 0.5`) থেকে ঢাল বেয়ে উঠেছিল এবং পাশের ছোট টিলায় (`Local Maximum`, `x = 0.3914`) পৌঁছেই ঢাল শূন্য হওয়ায় থেমে যায়। আর `Genetic Algorithm` ২০টি বিন্দু ছড়িয়ে দিয়ে আসল বৈশ্বিক চূড়া (`x = 7.6750`) খুঁজে পায়।
</details>

**প্রশ্ন ২:** `Genetic Algorithm`-এ `Elitism` (সেরা ১–২টিকে অপরিবর্তিত রাখা) কেন জরুরি?
<details>
<summary>উত্তর দেখতে ক্লিক করো</summary>

`Crossover` ও `Mutation`-এর ফলে কখনো কখনো নতুন সন্তান বাবা-মায়ের চেয়ে খারাপ হতে পারে। `Elitism` নিশ্চিত করে যে এখন পর্যন্ত পাওয়া সেরা সমাধানটি কখনো হারিয়ে যাবে না।
</details>

**প্রশ্ন ৩:** কোটি কোটি ওয়েটযুক্ত বড় `LLM` ট্রেন করতে সাধারণত `Genetic Algorithm`-এর বদলে `Backpropagation` কেন ব্যবহার করা হয়?
<details>
<summary>উত্তর দেখতে ক্লিক করো</summary>

কারণ নিউরাল নেটওয়ার্কের লস ফাংশন ডিফারেনশিয়েবল, তাই `Backpropagation` এক ধাপেই কোটি কোটি ওয়েটের সঠিক দিক বলে দেয়—যা `Black-Box` বিবর্তন সার্চের চেয়ে হাজার গুণ দ্রুত।
</details>

## ১০. Mastery Checklist ও নেভিগেশন

- [ ] `Feynman Test` পাস করেছি (আম বাগানের গল্প দিয়ে `GA` বোঝাতে পারি)।
- [ ] `Local vs Global Optimum`, `Selection`, `Crossover`, `Mutation` ও `Elitism` বুঝেছি।
- [ ] Python সিমুলেশন চালিয়ে `Gradient Ascent` (`2.1042`) বনাম `GA` (`10.0152`) পার্থক্য যাচাই করেছি।
- [ ] `Game Theory`, নৈতিক সীমারেখা এবং ৳০ কাগজের বিমান বিবর্তন ল্যাব সম্পন্ন করেছি।

| পূর্ববর্তী অধ্যায় | মূল সূচিপত্র | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 19: Contrastive Learning, CLIP ও JEPA](../20-contrastive-learning-clip-and-self-supervised-vision-language/lesson-19-contrastive-learning-clip-infonce-and-jepa.md) | [Part-00-Master-Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) | `আসছে (Lesson 21)` |
