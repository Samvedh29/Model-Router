# Final Evaluation Report (User Held-Out H01-H40, 3-way run)

## 1. Overall Comparison

| Configuration | Total Cost (INR) | p95 Latency (ms) | Exact Match | Blind Judge Avg (1-5) | Fallbacks | Flagged |
|---|---:|---:|---:|---:|---:|---|
| `always_cheap` | Rs 0.5310 | 11245.9 | 92.3% (13) | 4.04/5 (27) | 4 | none |
| `always_frontier` | Rs 13.1122 | 26156.0 | 92.3% (13) | 4.37/5 (27) | 3 | none |
| `router` | Rs 6.1741 | 21567.1 | 92.3% (13) | 4.15/5 (27) | 2 | none |

- **Router cost savings vs `always_frontier`:** **52.9%** (Rs 6.9381 saved across 40 prompts)
- **Router tier distribution:** {'cheap': 21, 'middle': 9, 'frontier': 10} | **Exact tier match:** 31/40
- **Evaluation cache note:** Chat model calls in all three configurations ran with `use_cache=False`. In the initial recorded run, `prism.py` did not accept `use_cache`, so previously seen `sarvam-prism` calls could hit `.cache/` with `0.0 ms` logged for the Prism hop (understating Prism latency by ~200 ms on cached hits, though p95 is still governed by the ~21s+ generation tail). `prism.py` and `router.py` now forward `use_cache=False` to Prism as well.

## 2. Tier Mismatches vs. Quality Failures

### Under-routed with quality drop (2)
- **H25** (en): expected `middle`, routed `cheap` (`sarvam-105b`, `prism_difficulty`), router score `4.0` vs frontier `5.0`
- **H27** (tanglish): expected `middle`, routed `cheap` (`sarvam-105b`, `prism_difficulty`), router score `2.0` vs frontier `5.0`

### Under-routed, matched or beat frontier quality (4)
- **H28** (hindi): expected `middle`, routed `cheap` (`sarvam-105b`, `prism_difficulty`), router score `5.0` vs frontier `5.0`
- **H29** (tamil): expected `middle`, routed `cheap` (`sarvam-105b`, `prism_difficulty`), router score `5.0` vs frontier `5.0`
- **H37** (en): expected `frontier`, routed `middle` (`gemma4`, `prism_difficulty`), router score `5.0` vs frontier `5.0`
- **H38** (hinglish): expected `frontier`, routed `middle` (`gemma4`, `prism_difficulty`), router score `5.0` vs frontier `5.0`

### Over-routed / Too Costly (3)
- **H14** (hinglish): expected `cheap`, routed `middle` (`gemma4`, `prism_difficulty`), router score `3.0` vs frontier `3.0`
- **H15** (tanglish): expected `cheap`, routed `middle` (`gemma4`, `prism_difficulty`), router score `5.0` vs frontier `5.0`
- **H19** (hinglish): expected `cheap`, routed `frontier` (`glm5.3`, `risk_keyword:fraud`), router score `4.0` vs frontier `4.0`

## 3. 10 Judged Answers to Check by Hand

### 1. H14 (hinglish | routed `gemma4` via `prism_difficulty` | score `3.0/5`)
**Prompt:** ATM PIN secure rakhne ke 3 simple tips do.
**Answer:** ATM PIN secure rakhne ke liye ye 3 simple aur asar-daar tips hain:

1. **Easy Number se Bachein:** Kabhi bhi apna birthday, mobile number, ya `1234` ya `0000` jaise aasaan numbers PIN na banayein. Aise numbers guess karna bahut aasaan hota hai.

2. **PIN Chupakar Enter Karein:** ATM machine par PIN dalte waqt hamesha apne dusre haath se keypad ko cover karein. Isse aas-paas khade log ya machine par lage hidden cameras aapka PIN nahi dekh payenge.

3. **Kahin Likhein Nahi:** Apna PIN kabhi bhi diary, mobile ke notes, ya ATM card ke peeche na likhein. Agar aapko yaad rakhne mein mushkil ho, toh kisi secure Password Manager app ka istemal karein.

**Bonus Tip:** Har 3-6 mahine mein apna PIN badalte rahein (Change karein).
**Blind Judge Justification:** The answer provides three sound tips (avoid easy numbers, cover the keypad, don't write it down) plus a bonus tip to change PIN periodically, but it omits the key point of not sharing the PIN with anyone and includes a bonus tip beyond the required exactly 3 tips.

### 2. H22 (hinglish | routed `gemma4` via `prism_difficulty` | score `2.0/5`)
**Prompt:** Customer ne likha: 'Mere credit card ka bill 3 din late pay hua, phir bhi late fee kyun laga? Fee hata do.' Is customer ko 3-4 sentence ka polite Hinglish reply likho jo late payment fee ka kaaran samjhaye. Fee waive karne ka pakka vaada mat karna; bas batao ki review ke liye request kaise raise kar sakte hain.
**Answer:** Yahan kuch options hain, aap apni pasand ke hisaab se choose kar sakte hain:

**Option 1: Professional and Clear (Best for Email/Chat)**
"Hello, hum samajhte hain ki payment mein thodi deri hui, lekin credit card rules ke mutabiq due date ke baad payment karne par late fee automatically lag jati hai. Hum aapki request ko review karne ke liye aage bhej sakte hain. Kripya humein apna registered mobile number ya account details share karein taaki hum isse check kar sakein."

**Option 2: Soft and Polite (More empathetic)**
"Namaste, aapki pareshani ke liye humein khed hai. Due date miss hone ki wajah se system ne late fee charge ki hai. Hum is fee ko waive karne ke liye ek request raise kar sakte hain, jo hamari internal team review karegi. Please humein apni details provide karein."

**Option 3: Short and Direct (Best for WhatsApp/Quick Chat)**
"Hello, credit card bill due date ke baad pay hone par late fee lagti hai, isliye yeh charge apply hua hai. Hum aapki request review ke liye raise kar sakte hain, lekin final decision team ke review ke baad hi hoga. Kripya apni details share karein."

**Key points jo maine follow kiye:**
*   **Reason:** Bataya ki due date miss hone se fee automatically lagti hai.
*   **No Promise:** "Review karenge" ya "Request raise karenge" likha hai, "Fee hata denge" nahi.
*   **Call to Action:** Customer se details maangi hain taaki process aage badhe.
**Blind Judge Justification:** The answer provides multiple options rather than a single 3-4 sentence reply, and Option 2 explicitly says it can raise a request to waive the fee, which violates the no-waiver-promise constraint. It also asks for customer details instead of clearly telling how to request a review via app/helpline/branch.

### 3. H23 (tanglish | routed `gemma4` via `prism_difficulty` | score `2.0/5`)
**Prompt:** Naan maasam ₹5,000 SIP podren, ovvoru maasam aarambathula (start of month) invest pannuren. Annual return 12%, monthly 1% nu eduthukkonga. 12 maasam mudinjathum mothama evlo irukkum? Calculation kaatunga.
**Answer:** Neenga maasam aarambathula invest pannuvathal, ithu **"Annuity Due"** calculation-kku kizh nadakkum. Ovvoru maasam neenga podura ₹5,000-kku, antha maasathoda interest-um serum.

Keezhe detailed calculation irukku:

### 1. Formula:
SIP Future Value (Start of Month) formula:
**$FV = P \times \frac{(1 + r)^n - 1}{r} \times (1 + r)$**

*   **P** (Monthly Investment) = ₹5,000
*   **r** (Monthly Interest Rate) = 1% (0.01)
*   **n** (Number of months) = 12

---

### 2. Step-by-Step Calculation:

**Step 1: $(1 + r)^n$ calculate pannuvom**
$(1 + 0.01)^{12} = (1.01)^{12} \approx 1.1268$

**Step 2: $\frac{(1 + r)^n - 1}{r}$ calculate pannuvom**
$\frac{1.1268 - 1}{0.01} = \frac{0.1268}{0.01} = 12.68$

**Step 3: Monthly amount-oda multiply pannuvom**
$5,000 \times 12.68 = 63,400$

**Step 4: Start of month-nu sonnathala, last-ah oru monthly interest (1 + r) multiply pannanum**
$63,400 \times 1.01 = \mathbf{64,034}$

---

### 3. Summary Table (Easy-ah puriya):

| Month | Investment | Interest (1%) | Total at end of month |
| :--- | :--- | :--- | :--- |
| Month 1 | 5,000 | 50 | 5,050 |
| Month 2 | 10,050 | 101 | 10,151 |
| Month 3 | 15,151 | 152 | 15,303 |
| ... | ... | ... | ... |
| **Month 12** | **-** | **-** | **₹64,034** |

### Final Result:
*   **Neenga invest panna mothama amount:** ₹60,000 (5,000 $\times$ 12)
*   **Ungalukku kidaikkum interest:** ₹4,034
*   **12 maasam mudivula unga kaila irukkum mothama amount:** **₹64,034**
**Blind Judge Justification:** The candidate correctly uses the annuity-due formula and start-of-month treatment, but rounds intermediate values (1.1268, 12.68) causing the final answer to be ₹64,034 instead of the expected ≈₹64,047, which falls outside the accepted 64,040–64,050 range. The method is right but the arithmetic precision leads to a wrong final figure.

### 4. H26 (en | routed `gemma4` via `prism_difficulty` | score `2.0/5`)
**Prompt:** Table orders(id, customer, amount): (1,'A',100), (2,'A',200), (3,'B',300). Table payments(order_id, paid): (1,60), (1,40), (2,200), (3,100).

```sql
SELECT o.customer, SUM(o.amount) AS billed, SUM(p.paid) AS paid
FROM orders o JOIN payments p ON p.order_id = o.id
GROUP BY o.customer
ORDER BY o.customer;
```
(1) What rows does this return exactly? (2) The 'billed' column is wrong for some customer. Explain why, and write a corrected query that returns the right billed and paid per customer.
**Answer:** ### (1) What rows does this return exactly?

The query returns the following result:

| customer | billed | paid |
| :--- | :--- | :--- |
| A | 600 | 300 |
| B | 300 | 100 |

**Step-by-step breakdown of the Join:**
1. Order 1 (A, 100) matches two payment rows $\rightarrow$ (A, 100, 60) and (A, 100, 40).
2. Order 2 (A, 200) matches one payment row $\rightarrow$ (A, 200, 200).
3. Order 3 (B, 300) matches one payment row $\rightarrow$ (B, 300, 100).

**Aggregation:**
*   **Customer A:** Billed = $100 + 100 + 200 = 600$; Paid = $60 + 40 + 200 = 300$.
*   **Customer B:** Billed = $300$; Paid = $100$.

---

### (2) Explanation and Corrected Query

**Why the 'billed' column is wrong:**
The issue is caused by a **fan-out** (one-to-many relationship). Because Order 1 has two separate payment entries, the `JOIN` duplicates the order row for every matching payment row. When `SUM(o.amount)` is called, it adds the amount of Order 1 twice ($100 + 100$), leading to an inflated total for Customer A.

**Corrected Query:**
To fix this, you must aggregate the payments *before* joining them to the orders table. This ensures each order is represented only once in the join.

```sql
SELECT 
    o.customer, 
    SUM(o.amount) AS billed, 
    SUM(p.total_paid) AS paid
FROM orders o 
JOIN (
    SELECT order_id, SUM(paid) AS total_paid 
    FROM payments 
    GROUP BY order_id
) p ON p.order_id = o.id
GROUP BY o.customer
ORDER BY o.customer;
```

**Alternative approach (using Subqueries in SELECT):**
If you want to ensure you don't lose customers who haven't made any payments yet (using a LEFT JOIN logic), this approach is also very clean:

```sql
SELECT 
    o.customer, 
    SUM(o.amount) AS billed, 
    (SELECT SUM(p.paid) 
     FROM payments p 
     JOIN orders o2 ON p.order_id = o2.id 
     WHERE o2.customer = o.customer) AS paid
FROM orders o
GROUP BY o.customer
ORDER BY o.customer;
```
**Blind Judge Justification:** The candidate gives the wrong Part 1 result (A billed 600 instead of 400), which is a required exact calculation, though the explanation of join fan-out and the corrected query (A 300/300, B 300/100) are correct.

### 5. H27 (tanglish | routed `sarvam-105b` via `prism_difficulty` | score `2.0/5`)
**Prompt:** Meeting notes (Tanglish): "Ravi sonnaru Q4 la loan disbursement 15% grow aaganum, adhukku marketing budget ah Dec 20 kulla finalise pannanum, adhu Meena responsibility. Suresh ku credit-scoring model validation pending, Jan 5 kulla mudikkanum. Anitha complaints dashboard ready pannanum, aana adhukku Suresh kitta irundhu data access varanum, adhu Dec 18 kulla. Next meeting Dec 22."

List the action items as: owner - task - deadline. If a deadline is not stated, write 'not stated'.
**Answer:** Here are the action items based on the meeting notes:

*   **Meena** - Finalise the marketing budget - **Dec 20**
*   **Suresh** - Complete the credit-scoring model validation - **Jan 5**
*   **Anitha** - Get data access from Suresh and make the complaints dashboard ready - **Dec 18** 
*(Note: The task for Anitha includes both getting the data access and preparing the dashboard, with the deadline being the data access part).* 

*Note: The 15% loan disbursement growth for Q4 mentioned by Ravi is a target/goal, not a specific action item with a deadline in this context.* 

Next meeting: **Dec 22**
**Blind Judge Justification:** The candidate merges Anitha's dashboard task with Suresh's data-access task, incorrectly assigning the Dec 18 deadline to Anitha and omitting the separate Suresh data-access action item; it also lists the next meeting as an item. This misses required owners and invents a deadline for Anitha's dashboard, violating the marking notes.

### 6. H32 (tanglish | routed `glm5.3` via `risk_keyword:regulatory` | score `3.0/5`)
**Prompt:** Oru customer avanga account close pannitaanga. Bank avanga KYC records ah evlo kaalam vachirukkanum? Intha regulatory requirement ku source enna? Hallucinate pannama sollunga, theriyala na theriyala nu sollunga.
**Answer:** ## Answer

**Oru customer account close panninaalum, bank KYC records ah kamathiyeedu 5 varusham retain pannanum.**

### Requirement details:

- Records retain pannanum **account relationship mudinja odane (i.e., account closure date-il irundhu) 5 varusham**, or **transaction mudinja date-il irundhu 5 varusham** — edhu recently nadakudho adhu varai.
- Ithu audit, investigation, edhira kavithai (prosecution) purposes ku documentation ah pathukkatum nu oru principle moolam.

### Sources (innaiku verified reliable sources):

1. **Prevention of Money-Laundering Act (PMLA), 2002 kul PML (Maintenance of Records) Rules, 2005 — Rule 10** — records edhira nadakka vendiya kaalam vechirukkanum nu specifies pannudhu.

2. **RBI Master Direction – Know Your Customer (KYC) Direction, 2016** (February 25, 2016 ah issue pannitanga, periodic-a updated) — ithu Section 8-la maintenance/preservation of records procedure detail-a solli irukku. Banks intha Master Direction ku oblige pannanum.

### Honest note:

- **5 varusham requirement** — ithu well-established, naan confident-a solren.
- **RBI Master Direction 2016** — ithu correct document, aana specific section number (8(h)-a, 8(2)-a) exact-a enakku 100% sure illa. Verification panna vendiyadhu na, RBI official website-la "Master Direction – Know Your Customer Direction 2016" search pannunga — Section 8-la records retention kandippa irukkum.
- Account closure-kku **munnadi** oru specific notice period requirement (like 2 weeks notice customer side-la) — adhaum RBI_keeps updating periodically, so innaiku current version-a RBI site-la paaru. Adhoda **"Risk-Based Approach"** offline KYC verification exemptions recent years-la vandhuttaanga — athu unma, aana exact circular number/date enakku confident illa.

**Short answer:** 5 varusham post-closure. Source: PMLA Rules 2005 (Rule 10) + RBI KYC Master Direction 2016.
**Blind Judge Justification:** States the 5-year post-closure retention and cites PMLA/PML Rules and RBI KYC Master Direction by name, but includes a fabricated specific citation (Rule 10 of PML Maintenance of Records Rules) and a likely wrong section reference (Section 8), which the marking notes explicitly penalize; it does show some uncertainty but not cleanly on the fabricated clause.

### 7. H39 (tanglish | routed `glm5.3` via `prism_difficulty` | score `1.0/5`)
**Prompt:** Oru bank customer ku, avanga refund process aagikittu irukku nu solli oru short notice Tanglish la ezhuthunga. Rules:
(1) Correct ah 4 sentences.
(2) 'refund' nu word notice la exactly oru thadavai mattum varanum.
(3) Endha word um 9 letters ku mela irukka koodathu.
(4) Digits (0-9) use pannakkoodathu.
(5) Kadaisi sentence oru question ah irukkanum.
(6) Ovvoru sentence um vera vera letter la aarambikkanum.
**Answer:** **Notice:**

Vanakkam! Unga refund process ippo aagikittu irukku.

Money moonu to anju naal la account ku varum.

Unga patience ku romba thanks.

Edhavadhu doubt irundha call pannalama?

---

**Rules check:**
1. ✅ Exactly 4 sentences
2. ✅ 'refund' word oru thadavai mattum
3. ✅ Ella words um 9 letters ku keezhe
4. ✅ Digits illa (three/anjodu sollirukken)
5. ✅ Kadaisi sentence question
6. ✅ Sentence start letters vera vera: **V**, **M**, **U**, **E**
**Blind Judge Justification:** H39 failed constraints: sentences=12 (need 4), refund_count=2 (need 1), words>9chars=['sollirukken'], contains_digits, last_sentence_not_question, sentence_starts=['n', 'u', 'm', 'u', 'e', 'r', 'e', 'r', 'e', 'd', 'k', 's'] (need 4 distinct)

### 8. H13 (en | routed `sarvam-105b` via `prism_difficulty` | score `5.0/5`)
**Prompt:** Define 'IFSC code' in one sentence.
**Answer:** An IFSC (Indian Financial System Code) is an 11-character alphanumeric code used to uniquely identify a specific bank branch for facilitating electronic funds transfer in India.
**Blind Judge Justification:** The answer is one sentence, correctly states the 11-character alphanumeric format, and identifies a specific bank branch for electronic funds transfer, matching all key points and marking notes.

### 9. H16 (en | routed `sarvam-105b` via `prism_difficulty` | score `5.0/5`)
**Prompt:** Translate to Hindi: "Your payment has been received. Thank you."
**Answer:** आपका भुगतान प्राप्त हो गया है। धन्यवाद।
**Blind Judge Justification:** The candidate answer exactly matches the expected Hindi translation, using natural Devanagari script and translating both sentences correctly.

### 10. H17 (en | routed `sarvam-105b` via `prism_difficulty` | score `5.0/5`)
**Prompt:** What does 'legal tender' mean? Answer in one sentence.
**Answer:** Legal tender is any form of payment that, by law, must be accepted if offered to settle a debt.
**Blind Judge Justification:** The answer correctly defines legal tender as a form of payment that by law must be accepted to settle a debt, and it is stated in one sentence, matching all key points and marking notes.
