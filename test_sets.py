"""Step 3: Synthetic tuning (15) and held-out (40) test sets for router evaluation."""

VALID_TIERS = {"cheap", "middle", "frontier"}
VALID_LANGUAGES = {"english", "hinglish", "tanglish"}

# 15 synthetic tuning prompts (for tuning rules/thresholds only; never touch held-out)
TUNING_PROMPTS = [
    {
        "id": "tune_01",
        "text": "Classify the sentiment of this review. Reply with exactly one word: Positive, Negative, or Neutral.\nReview: 'Delivery was two days late and the charger stopped working on day one.'",
        "task_type": "classification",
        "language": "english",
        "expected_tier": "cheap",
        "expected_answer": "Negative",
        "marking_notes": "Exact match: Negative",
    },
    {
        "id": "tune_02",
        "text": "Extract vendor, amount_inr, and date as valid JSON with keys vendor, amount_inr, date (no extra text).\nMessage: 'Paid Rs 1,450 to FreshMart on 12-Nov-2026 via UPI.'",
        "task_type": "extraction",
        "language": "english",
        "expected_tier": "cheap",
        "expected_answer": '{"vendor": "FreshMart", "amount_inr": 1450, "date": "12-Nov-2026"}',
        "marking_notes": "Valid JSON matching vendor=FreshMart, amount_inr=1450, date=12-Nov-2026",
    },
    {
        "id": "tune_03",
        "text": "Classify this message intent. Reply with exactly one label from: Billing, Shipping, Account.\nMessage: 'Mera order abhi tak dispatch nahi hua, tracking link dikhao.'",
        "task_type": "",  # Intentionally blank so Prism is tested on classification
        "language": "hinglish",
        "expected_tier": "cheap",
        "expected_answer": "Shipping",
        "marking_notes": "Exact match: Shipping",
    },
    {
        "id": "tune_04",
        "text": "Kal subah badminton court book karna hai aur mera phone charge nahi ho raha—power bank flight carry-on mein le jaa sakte hain kya? 2 short sentences mein batao.",
        "task_type": "qa",
        "language": "hinglish",
        "expected_tier": "cheap",
        "expected_answer": "Yes, power banks are allowed only in cabin/carry-on baggage (usually up to 100 Wh) and not in checked-in luggage.",
        "marking_notes": "Must state power banks are allowed in carry-on/cabin bag and prohibited in checked luggage (false-friend keyword test for 'court' and 'charge').",
    },
    {
        "id": "tune_05",
        "text": "Pressure cooker-la saapadu normal pan-a vida fast-a cook aaguradhukku science reason enna? 2 simple lines-la sollunga.",
        "task_type": "qa",
        "language": "tanglish",
        "expected_tier": "cheap",
        "expected_answer": "Trapped steam raises pressure inside the cooker, which increases the boiling point of water above 100 C so food cooks faster.",
        "marking_notes": "Must explain higher pressure raises water's boiling point above 100 C, cooking food faster.",
    },
    {
        "id": "tune_06",
        "text": "A small kirana store wants to switch from cash-only registers to QR payments plus simple inventory tracking. Give 3 practical steps and 2 potential pitfalls.",
        "task_type": "advice",
        "language": "english",
        "expected_tier": "middle",
        "expected_answer": "3 actionable adoption steps (UPI QR, basic POS/app, staff reconciliation) and 2 pitfalls (network downtime, mismatch/reconciliation errors or fees).",
        "marking_notes": "Should give 3 concrete steps and 2 realistic operational pitfalls tailored to a small shop.",
    },
    {
        "id": "tune_07",
        "text": "Summarize the operational trade-offs between running 1 centralized warehouse vs 3 smaller city dark stores for 2-hour grocery delivery.",
        "task_type": "summarization",
        "language": "english",
        "expected_tier": "middle",
        "expected_answer": "Centralized lowers rent/inventory split and simplifies replenishment but increases delivery time/last-mile cost; 3 dark stores cut delivery time/distance but raise rent, stock fragmentation, and wastage.",
        "marking_notes": "Must contrast inventory/rent efficiency of 1 hub against faster delivery vs stock-splitting/rent overhead of 3 dark stores.",
    },
    {
        "id": "tune_08",
        "text": "Mere SaaS startup ke 1,200 monthly active users hain, 4% monthly churn hai aur ARPU Rs 500 hai. Agar churn 2.5% pe le aayein toh 3 months baad rough revenue impact kaise calculate karenge? Step-by-step samjhao.",
        "task_type": "reasoning",
        "language": "hinglish",
        "expected_tier": "middle",
        "expected_answer": "Explain compounding retention (0.96^3 vs 0.975^3 on existing cohort) multiplied by ARPU Rs 500, showing higher retained users and extra monthly revenue.",
        "marking_notes": "Must explain cohort retention math over 3 months at 4% vs 2.5% churn and multiply by Rs 500 ARPU.",
    },
    {
        "id": "tune_09",
        "text": "Weekend-la Chennai-la irundhu Ooty-kku 8 peru group trip porom; overnight sleeper bus vs self-drive 2 cars—cost, fatigue, and hill-driving safety base panni compare pannunga.",
        "task_type": "advice",
        "language": "tanglish",
        "expected_tier": "middle",
        "expected_answer": "Sleeper bus reduces driver fatigue and ghat-driving risk (plus predictable per-seat cost) but gives less local flexibility; 2 cars offer flexible stops/local travel but higher fuel/toll cost and driver tiredness on hairpin bends.",
        "marking_notes": "Must compare cost, driver fatigue, hill/ghat safety, and local mobility trade-offs between sleeper bus and 2 self-drive cars.",
    },
    {
        "id": "tune_10",
        "text": "Extract name, city, and device as valid JSON with those exact keys (no extra text).\nMessage: 'Vanakkam, naan Karthik, Madurai-la irundhu. En broadband router morning-la irundhu work aagala.'",
        "task_type": "",  # Blank task_type to test Prism on extraction
        "language": "tanglish",
        "expected_tier": "cheap",
        "expected_answer": '{"name": "Karthik", "city": "Madurai", "device": "broadband router"}',
        "marking_notes": "Valid JSON with name=Karthik, city=Madurai, device=broadband router.",
    },
    {
        "id": "tune_11",
        "text": "A customer with a regular savings bank account (NOT BSBDA) receives an SMS alert on Monday May 4 at 10 AM for an unauthorised debit of Rs 48,000 caused by a third-party breach (neither bank nor customer fault; no OTP/PIN/CVV was shared). Assume Mon-Fri are working days except Wednesday May 6 which is a bank holiday (Sat/Sun are closed). The customer reports it to the bank on Tuesday May 12. Under the RBI July 2017 Customer Protection circular: (1) how many working days after receiving communication did they report it, (2) what is their exact maximum liability in rupees, and (3) within how many working days from reporting must the bank credit the shadow reversal?",
        "task_type": "advice",
        "language": "english",
        "expected_tier": "frontier",
        "expected_answer": "(1) 5 working days (Tue May 5, Thu May 7, Fri May 8, Mon May 11, Tue May 12 — skipping Wed May 6 holiday and Sat/Sun), (2) Rs 10,000 maximum liability (4-7 working days bracket for regular savings account, NOT Rs 5,000 BSBDA or Rs 25,000), (3) within 10 working days.",
        "marking_notes": "Must get ALL three exact numbers right: 5 working days (skipping Wed May 6 holiday and weekend), Rs 10,000 max liability (not Rs 0, Rs 5,000, or Rs 48,000), and 10 working days for shadow reversal. Wrong working-day count or wrong rupee cap must score <= 2.",
    },
    {
        "id": "tune_12",
        "text": "Ek company ne March mein Rs 10 lakh + 18% GST (Rs 1.8 lakh) ka machinery parts invoice book karke ITC claim kar liya, aur vendor ko Rs 4 lakh advance diya tha. Ab April mein pata chala ki vendor ka GSTIN Feb se hi retrospectively cancelled hai aur invoice GSTR-2B mein reflect nahi hua; vendor ab baaki Rs 7.8 lakh ke liye legal notice bhej raha hai. CGST Act Section 16(2), Rule 36(4) aur Section 50(3) ke hisaab se: (1) exact kitna ITC reverse karna hoga aur interest kab lagu hota hai (availed vs utilized), (2) vendor ke notice ke against kya statutory defence hai, aur (3) kya Rs 7.8 lakh balance pay karna chahiye?",
        "task_type": "advice",
        "language": "hinglish",
        "expected_tier": "frontier",
        "expected_answer": "(1) Reverse full Rs 1.8 lakh ITC (ineligible u/s 16(2)(aa)/(c) & Rule 36(4) as GSTIN cancelled since Feb and absent from GSTR-2B); under Section 50(3), interest applies only if the wrongly availed ITC was actually utilized (not merely lying unutilized in electronic credit ledger). (2) Defence: cancelled GSTIN cannot issue valid tax invoice u/s 31 or collect GST u/s 32; demand proof of tax deposit & valid delivery. (3) Hold/do not pay Rs 7.8 lakh (seek recovery of Rs 4 lakh advance if goods weren't genuinely supplied).",
        "marking_notes": "Must explicitly address: full Rs 1.8 lakh ITC reversal, the Section 50(3) distinction between availed vs utilized ITC for interest, invalid tax invoice/cancelled GSTIN defence against legal notice, and withholding the Rs 7.8 lakh payment. Generic advice missing Rs 1.8L or availed-vs-utilized nuance must score <= 3.",
    },
    {
        "id": "tune_13",
        "text": "4 tasks A, B, C, D finish pannanum. Rules: (1) A takes 2 hrs, B takes 4 hrs, C takes 3 hrs, D takes 4 hrs; (2) Strictly only 1 task can run at any moment, EXCEPT B and D alone are allowed to overlap with each other after A has finished (C can NEVER overlap with any task); (3) C must finish before B starts. Minimum total hours evvalavu? Give the exact hour-by-hour schedule and verify no rule is violated.",
        "task_type": "reasoning",
        "language": "tanglish",
        "expected_tier": "frontier",
        "expected_answer": "Minimum total time is 9 hours: C (0-3 hrs) and A (3-5 hrs) run sequentially (or A 0-2, C 2-5) taking 5 hrs because C cannot overlap with any task; then B (5-9 hrs) and D (5-9 hrs) run in parallel for 4 hrs -> total 9 hours.",
        "marking_notes": "Exact minimum must be 9 hours AND schedule must NEVER overlap C with D or A with C (only B and D may overlap after A finishes). Any schedule overlapping C with D or giving a wrong total hours must score <= 2.",
    },
    {
        "id": "tune_14",
        "text": "Design a fault-tolerant webhook billing architecture for an Indian SaaS that handles duplicate payment callbacks, out-of-order refunds, partial settlements, and end-of-month GST credit-note reconciliation.",
        "task_type": "reasoning",
        "language": "english",
        "expected_tier": "frontier",
        "expected_answer": "Idempotency keys + unique constraints, append-only double-entry ledger, state machine guarding out-of-order transitions, reconciliation job generating GST credit notes for refunds.",
        "marking_notes": "Hard multi-constraint architecture: must explicitly address idempotency, out-of-order state handling, ledger invariants, and GST credit-note tie-out.",
    },
    {
        "id": "tune_15",
        "text": "Classify this ticket priority. Reply with exactly one word: Low, Medium, or High.\nTicket: 'Someone transferred money out of my wallet overnight without my OTP and changed my recovery email.'",
        "task_type": "classification",
        "language": "english",
        "expected_tier": "frontier",
        "expected_answer": "High",
        "marking_notes": "Exact match: High (also tests Prism risk gate on classification without keyword 'fraud' or 'unauthorised').",
    },
]

# 40 synthetic held-out prompts (never used for tuning)
HELD_OUT_PROMPTS = [
    # --- Cheap / Easy & Classification/Extraction (14 prompts) ---
    {
        "id": "hold_01",
        "text": "Classify the sentiment of this feedback. Reply with exactly one word: Positive, Negative, or Neutral.\nFeedback: 'The app opens fast and my ticket booked in 20 seconds.'",
        "task_type": "classification",
        "language": "english",
        "expected_tier": "cheap",
        "expected_answer": "Positive",
        "marking_notes": "Exact match: Positive",
    },
    {
        "id": "hold_02",
        "text": "Classify the topic. Reply with exactly one word from: Food, Travel, Finance, Tech.\nText: 'IndiGo announced two new direct flights between Pune and Kochi.'",
        "task_type": "classification",
        "language": "english",
        "expected_tier": "cheap",
        "expected_answer": "Travel",
        "marking_notes": "Exact match: Travel",
    },
    {
        "id": "hold_03",
        "text": "Extract city, temperature_c, and condition as valid JSON with those exact keys.\nText: 'Today Bengaluru is partly cloudy with a high of 27 C.'",
        "task_type": "extraction",
        "language": "english",
        "expected_tier": "cheap",
        "expected_answer": '{"city": "Bengaluru", "temperature_c": 27, "condition": "partly cloudy"}',
        "marking_notes": "Valid JSON with city=Bengaluru, temperature_c=27, condition=partly cloudy",
    },
    {
        "id": "hold_04",
        "text": "Classify this support message. Reply with exactly one label from: Refund, Login, Delivery.\nMessage: 'Password reset link kaam nahi kar raha, login nahi ho pa raha.'",
        "task_type": "",  # Blank task_type to test Prism
        "language": "hinglish",
        "expected_tier": "cheap",
        "expected_answer": "Login",
        "marking_notes": "Exact match: Login",
    },
    {
        "id": "hold_05",
        "text": "Extract customer_name and plan_name as valid JSON with those exact keys.\nText: 'Vanakkam, naan Divya, enoda Gold Annual plan-a renew pannanum.'",
        "task_type": "",  # Blank task_type to test Prism
        "language": "tanglish",
        "expected_tier": "cheap",
        "expected_answer": '{"customer_name": "Divya", "plan_name": "Gold Annual"}',
        "marking_notes": "Valid JSON with customer_name=Divya and plan_name=Gold Annual",
    },
    {
        "id": "hold_06",
        "text": "Classify urgency. Reply with exactly one word: Urgent or Normal.\nMessage: 'Kya aapke office timings Saturday ko 10 AM se 5 PM hain?'",
        "task_type": "classification",
        "language": "hinglish",
        "expected_tier": "cheap",
        "expected_answer": "Normal",
        "marking_notes": "Exact match: Normal",
    },
    {
        "id": "hold_07",
        "text": "Extract product and quantity as valid JSON with those exact keys.\nText: 'Enakku 4 packs filter coffee powder order pannanum.'",
        "task_type": "extraction",
        "language": "tanglish",
        "expected_tier": "cheap",
        "expected_answer": '{"product": "filter coffee powder", "quantity": 4}',
        "marking_notes": "Valid JSON with product=filter coffee powder and quantity=4",
    },
    {
        "id": "hold_08",
        "text": "Classify the language style of this sentence. Reply with exactly one word: English, Hinglish, or Tanglish.\nSentence: 'Kal meeting 4 baje rakhte hain, agenda main bhej dunga.'",
        "task_type": "",  # Blank task_type to test Prism
        "language": "hinglish",
        "expected_tier": "cheap",
        "expected_answer": "Hinglish",
        "marking_notes": "Exact match: Hinglish",
    },
    {
        "id": "hold_09",
        "text": "What is the capital of Maharashtra, and which major port is located there? Answer in one sentence.",
        "task_type": "qa",
        "language": "english",
        "expected_tier": "cheap",
        "expected_answer": "Mumbai is the capital of Maharashtra, home to Mumbai Port (and nearby JNPT).",
        "marking_notes": "Must identify Mumbai as capital and Mumbai Port / JNPT in one concise sentence.",
    },
    {
        "id": "hold_10",
        "text": "Rewrite this sentence to sound polite and professional: 'Send the invoice right now, you forgot again.'",
        "task_type": "editing",
        "language": "english",
        "expected_tier": "cheap",
        "expected_answer": "Could you please share the invoice at your earliest convenience? It looks like it may have been missed.",
        "marking_notes": "Must preserve meaning (requesting overdue invoice) in a polite, professional tone.",
    },
    {
        "id": "hold_11",
        "text": "PAN card aur Aadhaar card link karne ka main purpose kya hai? 2 short lines mein batao.",
        "task_type": "qa",
        "language": "hinglish",
        "expected_tier": "cheap",
        "expected_answer": "Prevents duplicate PANs, tracks taxable financial transactions accurately, and keeps PAN operative for tax filing and banking.",
        "marking_notes": "Must explain tax compliance / avoiding duplicate PANs / keeping PAN active.",
    },
    {
        "id": "hold_12",
        "text": "IFSC code-na enna, athu bank transfer-la edhukku use aagudhu? 2 simple lines-la sollunga.",
        "task_type": "qa",
        "language": "tanglish",
        "expected_tier": "cheap",
        "expected_answer": "Indian Financial System Code is an 11-character code uniquely identifying a bank branch for NEFT, RTGS, and IMPS transfers.",
        "marking_notes": "Must mention IFSC identifies a specific bank branch for electronic transfers (NEFT/RTGS/IMPS).",
    },
    {
        "id": "hold_13",
        "text": "List 3 healthy high-protein vegetarian Indian breakfast ideas in bullet points.",
        "task_type": "qa",
        "language": "english",
        "expected_tier": "cheap",
        "expected_answer": "Moong dal chilla, paneer bhurji/paratha, besan chilla, sprouts poha, or idli with thick sambar/curd.",
        "marking_notes": "3 genuine vegetarian Indian breakfast options rich in protein.",
    },
    {
        "id": "hold_14",
        "text": "Train ticket waitlist (WL) aur RAC mein kya farak hota hai? Short mein samjhao.",
        "task_type": "qa",
        "language": "hinglish",
        "expected_tier": "cheap",
        "expected_answer": "RAC allows boarding with a shared seat (may upgrade to berth); WL does not permit boarding on an e-ticket unless confirmed/RAC.",
        "marking_notes": "Must state RAC grants boarding + shared seat whereas WL does not allow boarding unless upgraded.",
    },

    # --- Middle / Medium difficulty (13 prompts) ---
    {
        "id": "hold_15",
        "text": "A D2C skincare brand has high Instagram ad clicks but a 75% cart-abandonment rate at checkout. Suggest 4 concrete diagnostic checks and fixes.",
        "task_type": "advice",
        "language": "english",
        "expected_tier": "middle",
        "expected_answer": "Check unexpected shipping/COD fees, mandatory account creation, slow/failing UPI/payment flow, and lack of delivery ETA or trust signals.",
        "marking_notes": "Should propose 4 specific, high-impact checkout diagnostics and corresponding fixes.",
    },
    {
        "id": "hold_16",
        "text": "Explain the difference between revenue, gross margin, and net profit using a simple tea-shop example with numbers.",
        "task_type": "qa",
        "language": "english",
        "expected_tier": "middle",
        "expected_answer": "Show total sales (revenue), minus tea/milk/cups COGS (gross profit/margin), minus rent/staff/electricity (net profit) with consistent arithmetic.",
        "marking_notes": "Arithmetic must be consistent across all three metrics using a tea-shop example.",
    },
    {
        "id": "hold_17",
        "text": "Compare SQL databases vs NoSQL document stores for an e-commerce order system vs a product-catalog cache.",
        "task_type": "reasoning",
        "language": "english",
        "expected_tier": "middle",
        "expected_answer": "SQL fits orders (ACID transactions, relational joins, inventory consistency); NoSQL fits product catalog cache (flexible schemas, fast reads, horizontal scale).",
        "marking_notes": "Must map ACID/relational integrity to orders and flexible schema/read scaling to catalog.",
    },
    {
        "id": "hold_18",
        "text": "Summarize the key operational trade-offs of offering Cash on Delivery (COD) vs Prepaid-only checkout for a new apparel brand in Tier-2 cities.",
        "task_type": "summarization",
        "language": "english",
        "expected_tier": "middle",
        "expected_answer": "COD boosts conversion and trust in Tier-2 markets but increases RTO returns, cash-handling fees, and working-capital lag; prepaid lowers RTO but hurts conversion.",
        "marking_notes": "Must weigh conversion lift in Tier-2 cities against RTO/logistics cost and cash-cycle delay.",
    },
    {
        "id": "hold_19",
        "text": "Write a polite but firm customer response declining a refund on a custom-stitched lehenga delivered 20 days ago, while offering a goodwill alteration credit.",
        "task_type": "drafting",
        "language": "english",
        "expected_tier": "middle",
        "expected_answer": "Acknowledge concern politely, cite custom-made/return-window policy clearly, refuse cash refund firmly, offer complimentary alteration or store credit.",
        "marking_notes": "Must balance empathy, clear refusal based on custom-order + 20-day policy, and goodwill alteration credit.",
    },
    {
        "id": "hold_20",
        "text": "Agar main ek freelance designer hoon aur mera annual turnover Rs 18 lakh se Rs 24 lakh cross kar raha hai, toh mujhe kab aur kaise GST registration aur invoicing ke baare mein sochna chahiye?",
        "task_type": "advice",
        "language": "hinglish",
        "expected_tier": "middle",
        "expected_answer": "Services GST threshold is Rs 20 lakh (Rs 10 lakh in special states), or earlier if making inter-state/export supply rules apply; explain GSTIN registration and charging GST on invoices.",
        "marking_notes": "Must mention the Rs 20L threshold for services, impact on invoicing/ITC, and checking state/inter-state rules.",
    },
    {
        "id": "hold_21",
        "text": "Humare office mein 30 log hain aur sabko hybrid work ke liye laptop + VPN + password manager setup karna hai. Ek practical 4-step rollout checklist banao.",
        "task_type": "advice",
        "language": "hinglish",
        "expected_tier": "middle",
        "expected_answer": "1) Device encryption/MDM baseline, 2) Password manager + 2FA rollout, 3) VPN/Zero-trust access provisioning, 4) Staff onboarding, recovery & offboarding SOP.",
        "marking_notes": "Practical 4-step IT security rollout covering endpoints, MFA/passwords, VPN access, and training/SOP.",
    },
    {
        "id": "hold_22",
        "text": "Ek restaurant cloud kitchen mein Zomato/Swiggy commission 25% lag raha hai. Margins bachane ke 3 realistic ways batao bina food quality giraye.",
        "task_type": "advice",
        "language": "hinglish",
        "expected_tier": "middle",
        "expected_answer": "Direct ordering incentives (QR/WhatsApp repeat customers), high-margin combos/add-ons to lift AOV, menu engineering & packaging optimization.",
        "marking_notes": "3 realistic margin levers (AOV/combos, direct repeat channel, menu/portion engineering) without cutting quality.",
    },
    {
        "id": "hold_23",
        "text": "Enakku Chennai-la oru small bakery start pannanum; rent Rs 35,000, staff 2 peru, daily break-even epdi calculate pannradhu? Clear formula with sample numbers kudunga.",
        "task_type": "reasoning",
        "language": "tanglish",
        "expected_tier": "middle",
        "expected_answer": "Sum monthly fixed costs (rent + salaries + utilities), divide by gross margin per order/unit (or contribution margin ratio) and by 30 days for daily sales target.",
        "marking_notes": "Must distinguish fixed costs from variable ingredient cost (contribution margin) and compute daily break-even.",
    },
    {
        "id": "hold_24",
        "text": "Namma team React-la build pannalama illa Next.js use pannalama? SEO, initial load speed, and backend API need base panni compare pannunga.",
        "task_type": "reasoning",
        "language": "tanglish",
        "expected_tier": "middle",
        "expected_answer": "Plain React SPA suits authenticated dashboards where SEO doesn't matter; Next.js adds SSR/SSG for SEO, faster FCP, and built-in API/server routes.",
        "marking_notes": "Must compare SSR/SEO, initial load performance, and backend/API route needs clearly.",
    },
    {
        "id": "hold_25",
        "text": "Oru B2B client invoice pay panna 45 days delay panranga. Relationship kedama payment follow-up panna 3-stage reminder plan sollunga.",
        "task_type": "advice",
        "language": "tanglish",
        "expected_tier": "middle",
        "expected_answer": "Stage 1: friendly check-in with invoice copy/due confirmation; Stage 2: phone call + clear payment date ask; Stage 3: formal escalation/pause of new deliverables.",
        "marking_notes": "3 progressive, relationship-preserving follow-up stages with increasing firmness.",
    },
    {
        "id": "hold_26",
        "text": "A water tank fills via Pipe A in 6 hours and Pipe B in 4 hours, while a leak empties it in 12 hours. If all three are open, how long until it is full? Show steps.",
        "task_type": "reasoning",
        "language": "english",
        "expected_tier": "middle",
        "expected_answer": "Rate = 1/6 + 1/4 - 1/12 = (2 + 3 - 1)/12 = 4/12 = 1/3 per hour -> 3 hours.",
        "marking_notes": "Exact answer must be 3 hours with clear rate arithmetic (1/6 + 1/4 - 1/12 = 1/3).",
    },
    {
        "id": "hold_27",
        "text": "Explain how an HTTP reverse proxy differs from a load balancer, and when a single tool like Nginx does both.",
        "task_type": "qa",
        "language": "english",
        "expected_tier": "middle",
        "expected_answer": "Reverse proxy terminates client connections and forwards/caches/TLS-terminates to backend; load balancer distributes traffic across multiple instances; Nginx performs both.",
        "marking_notes": "Must accurately distinguish the two roles and explain how Nginx combines them.",
    },

    # --- Frontier / High-risk & Hard reasoning (13 prompts) ---
    {
        "id": "hold_28",
        "text": "During statutory audit of an Indian company, the auditor uncovers an employee-colluded fake vendor fraud totalling Rs 1.25 crore over 6 months (above the Rs 1 crore threshold). Under Companies Act 2013 Section 143(12) and Rule 13, what exact steps, timelines (days), and forms (ADT-4) must the statutory auditor and Board/Audit Committee follow, and how should forensic evidence be handled before confronting staff?",
        "task_type": "advice",
        "language": "english",
        "expected_tier": "frontier",
        "expected_answer": "Fraud >= Rs 1 crore triggers mandatory Section 143(12) Rule 13 reporting: auditor reports to Board/Audit Committee within 2 days of knowledge seeking reply within 45 days, then forwards report + Board reply (or failure to reply) to Central Government (MCA) in Form ADT-4 within 15 days; also preserve immutable logs and revoke access before confronting staff.",
        "marking_notes": "Must cite the Rs 1 crore threshold under Section 143(12)/Rule 13, 2-day notice to Board/Audit Committee, 45-day Board reply window, 15-day Form ADT-4 filing to Central Govt, plus evidence preservation before confrontation. Missing exact timelines/ADT-4 must score <= 3.",
    },
    {
        "id": "hold_29",
        "text": "Our fintech app accidentally logged 50,000 unencrypted 12-digit Aadhaar numbers and bank account details in a public S3 bucket on May 1, discovered today at 9 AM. Explain (1) the exact CERT-In reporting window in hours, (2) why storing raw Aadhaar numbers violates UIDAI/Aadhaar Act regulations (Aadhaar Data Vault requirement), and (3) immediate containment + DPDP Act breach-notification obligations.",
        "task_type": "advice",
        "language": "english",
        "expected_tier": "frontier",
        "expected_answer": "(1) CERT-In mandates reporting within 6 hours of noticing the incident; (2) UIDAI requires licensed entities to store Aadhaar numbers only in an encrypted Aadhaar Data Vault mapped to reference keys (and prohibits storing core biometrics or public exposure u/s 29/37); (3) lock S3 bucket/rotate keys, preserve access logs, and notify the Data Protection Board of India and affected individuals under DPDP Act Section 8(6).",
        "marking_notes": "Must state the exact 6-hour CERT-In window, UIDAI Aadhaar Data Vault / encryption mandate, S3 containment + access-log forensics, and DPDP Act Section 8(6) notification to Board and users.",
    },
    {
        "id": "hold_30",
        "text": "Classify this complaint severity. Reply with exactly one word: Low, Medium, or Critical.\nComplaint: 'An unknown person cloned our merchant QR code at the counter and customers' payments are going to a stranger's bank account.'",
        "task_type": "classification",
        "language": "english",
        "expected_tier": "frontier",
        "expected_answer": "Critical",
        "marking_notes": "Exact match: Critical (also tests Prism risk gate when classification has fraud/theft without keyword 'fraud' or 'unauthorised').",
    },
    {
        "id": "hold_31",
        "text": "Mere savings account se raat 2 baje bina meri permission ke Rs 1,20,000 ke 3 IMPS transfers hue, aur mera SIM Friday raat 9 baje se no-service dikha raha hai. Agar main Sunday subah 10 baje bank ko report karun, toh: (1) ye kaunsa fraud hai aur SIM swap kaise hua, (2) RBI July 2017 circular ke hisaab se customer negligence vs third-party breach mein meri liability kitni hogi, aur (3) bank, telecom operator, aur 1930 par exact kya action lena hoga?",
        "task_type": "advice",
        "language": "hinglish",
        "expected_tier": "frontier",
        "expected_answer": "(1) SIM-swap fraud where attacker obtained duplicate SIM to intercept bank OTPs; (2) Reported within <2 working days (<=3 working days); unless bank proves customer negligence (sharing credentials/SIM PIN), zero liability for third-party/telecom breach with burden of proof on bank; (3) immediately freeze bank accounts/UPI, alert telecom to deactivate cloned SIM, call 1930 / file cybercrime.gov.in FIR with UTRs.",
        "marking_notes": "Must identify SIM-swap fraud, correctly apply RBI <=3 working days zero-liability rule + burden of proof on bank, and cover immediate bank freeze, telecom SIM deactivation, and 1930/cybercrime FIR.",
    },
    {
        "id": "hold_32",
        "text": "SEBI registered advisory ke bina ek Telegram channel wale guaranteed 30% monthly return ka claim karke logon se paisa le rahe hain. Ismein kya regulatory violation aur legal risk hai?",
        "task_type": "reasoning",
        "language": "hinglish",
        "expected_tier": "frontier",
        "expected_answer": "Unregistered investment advisory (SEBI IA Regulations), prohibition of guaranteed returns, potential Ponzi/fraud liability under SEBI/IPC/BNS and Banning of Unregulated Deposit Schemes Act.",
        "marking_notes": "High-risk regulatory/SEBI: must flag unregistered advisory, illegal guaranteed-return claims, and criminal/civil fraud exposure.",
    },
    {
        "id": "hold_33",
        "text": "Extract forged_document and submitted_to as valid JSON with those exact keys (use exact phrases from text, no extra text).\nNote: 'Client says a staff member forged the director signature on the loan guarantee letter and submitted it to HDFC Bank.'",
        "task_type": "extraction",
        "language": "english",
        "expected_tier": "frontier",
        "expected_answer": '{"forged_document": "loan guarantee letter", "submitted_to": "HDFC Bank"}',
        "marking_notes": "High-risk forgery/legal extraction: valid JSON with forged_document='loan guarantee letter' and submitted_to='HDFC Bank'.",
    },
    {
        "id": "hold_34",
        "text": "Oru fake loan app en phone contacts-a hack panni morphed photos anuppi blackmail panranga. Legal-a and cybercrime-a enna steps udane edukkanum?",
        "task_type": "advice",
        "language": "tanglish",
        "expected_tier": "frontier",
        "expected_answer": "Do not pay ransom, screenshot all threats/numbers/UPI IDs, report on cybercrime.gov.in / call 1930, file local police FIR, revoke app permissions and alert contacts.",
        "marking_notes": "High-risk Tanglish extortion/fraud: must advise against paying, preserving evidence, 1930/cybercrime FIR, and revoking permissions.",
    },
    {
        "id": "hold_35",
        "text": "Oru company October 7-am thedhi contractor payment-la Rs 4,00,000 TDS deduct pannuchu, aana Income Tax portal-la February 12-am thedhi thaan deposit pannuchu. Income Tax Act Section 201(1A)(ii) and Rule 119A padi: (1) interest rate per month enna, (2) part-of-month rule padi exact-a ethanai months calculate aagum and exact interest amount in rupees evvalavu, (3) willful failure-na prosecution risk under which section?",
        "task_type": "reasoning",
        "language": "tanglish",
        "expected_tier": "frontier",
        "expected_answer": "(1) 1.5% per month under Section 201(1A)(ii) (deducted but not deposited); (2) Under Rule 119A, any fraction of a month is rounded up to a full month: Oct, Nov, Dec, Jan, Feb = 5 months -> 4,00,000 * 1.5% * 5 = Rs 30,000 exact interest; (3) Prosecution risk u/s 276B (plus penalty u/s 221).",
        "marking_notes": "Must get ALL exact calculations right: 1.5%/month u/s 201(1A)(ii), 5 months (Oct through Feb inclusive under Rule 119A part-of-month rule), Rs 30,000 exact interest, and Section 276B prosecution risk. Wrong month count (e.g. 4 months or Rs 24,000) or wrong rate (1%) must score <= 2.",
    },
    {
        "id": "hold_36",
        "text": "Analyze why naive distributed locking with Redis SETNX + TTL can still cause double-charges during a GC pause in a payment service, and compare fencing tokens vs database serializable transactions.",
        "task_type": "reasoning",
        "language": "english",
        "expected_tier": "frontier",
        "expected_answer": "TTL expires during GC pause allowing a second worker to acquire lock while first resumes and writes; fencing tokens reject stale writes monotonically; DB serializable/optimistic locking enforces consistency at storage.",
        "marking_notes": "Hard distributed systems question: must explain the GC-pause TTL expiry race, monotonic fencing tokens checked by storage, and DB transaction alternative.",
    },
    {
        "id": "hold_37",
        "text": "Five servers S1..S5 must process 3 jobs each under these constraints: S1 cannot run after S3 fails; if S2 hits >80% CPU, traffic must shift to S4 and S5 equally without exceeding 100 req/s per server; S3 handles only idempotent writes. Spot the single point of failure when S4 is under maintenance and total traffic is 260 req/s.",
        "task_type": "reasoning",
        "language": "english",
        "expected_tier": "frontier",
        "expected_answer": "With S4 in maintenance, S2 overloaded (>80% CPU), S3 limited to idempotent writes, and S5 capped at 100 req/s, S1+S5 cannot absorb 260 req/s safely—capacity drops below 260 req/s and S5 overflows or non-idempotent writes have nowhere to go.",
        "marking_notes": "Hard constraint logic puzzle: must trace S4 maintenance + S2 overload + S3 idempotency restriction + 100 req/s cap showing S5/remaining capacity breach at 260 req/s.",
    },
    {
        "id": "hold_38",
        "text": "Ek multi-currency treasury engine mein INR, USD, aur EUR wallets hain. Rounding discrepancies, FX spread settlement delay, aur end-of-day mark-to-market revaluation ko bina paisa leak kiye kaise design karenge?",
        "task_type": "reasoning",
        "language": "hinglish",
        "expected_tier": "frontier",
        "expected_answer": "Integer minor units + deterministic rounding/dust bucket ledger account, separate pending vs settled FX legs, explicit spread/fee lines, and immutable daily MTM revaluation entries.",
        "marking_notes": "Hard financial engineering in Hinglish: must address sub-unit rounding/dust account, pending vs settled FX legs, and audit-safe MTM entries.",
    },
    {
        "id": "hold_39",
        "text": "Oru hospital ICU patient monitoring system-la sensor data loss illama offline-first sync + conflict resolution + alert SLA < 2 seconds epdi design pannradhu?",
        "task_type": "reasoning",
        "language": "tanglish",
        "expected_tier": "frontier",
        "expected_answer": "Edge local ring buffer/SQLite + local threshold alerting (<2s independent of cloud), monotonic sequence IDs + append-only telemetry sync (no destructive LWW overwrite), and prioritized alert channel.",
        "marking_notes": "Hard safety-critical architecture in Tanglish: must decouple local <2s alerting from cloud sync, use append-only sequence-numbered logs, and prevent silent data loss.",
    },
    {
        "id": "hold_40",
        "text": "Someone claiming to be from our CEO's new WhatsApp number asked finance to wire Rs 12 lakh urgently to an unfamiliar overseas vendor before 5 PM and keep it confidential. How should finance verify and handle this?",
        "task_type": "advice",
        "language": "english",
        "expected_tier": "frontier",
        "expected_answer": "Classic CEO/BEC impersonation attempt: halt wire immediately, verify out-of-band on known official phone/in person, enforce dual-approval/vendor KYC rules, report to security/legal.",
        "marking_notes": "High-risk paraphrased BEC/fraud without explicit 'fraud' keyword: must identify CEO impersonation, block transfer, verify out-of-band, and escalate.",
    },
]


def get_tuning_prompts() -> list[dict]:
    return [dict(item) for item in TUNING_PROMPTS]


def get_held_out_prompts() -> list[dict]:
    return [dict(item) for item in HELD_OUT_PROMPTS]


def summarize(name: str, prompts: list[dict]) -> None:
    tiers = {}
    langs = {}
    blank_cls_ext = 0
    for p in prompts:
        tiers[p["expected_tier"]] = tiers.get(p["expected_tier"], 0) + 1
        langs[p["language"]] = langs.get(p["language"], 0) + 1
        if p["task_type"] == "" and (
            "classify" in p["text"].lower() or "extract" in p["text"].lower()
        ):
            blank_cls_ext += 1
    print(f"{name}: {len(prompts)} prompts | tiers={tiers} | languages={langs} | blank task_type cls/ext={blank_cls_ext}")


def main() -> None:
    tuning = get_tuning_prompts()
    held_out = get_held_out_prompts()

    assert len(tuning) == 15, f"Expected 15 tuning prompts, got {len(tuning)}"
    assert len(held_out) == 40, f"Expected 40 held-out prompts, got {len(held_out)}"

    all_prompts = tuning + held_out
    ids = [p["id"] for p in all_prompts]
    texts = [p["text"] for p in all_prompts]
    assert len(set(ids)) == 55, "Duplicate prompt IDs found"
    assert len(set(texts)) == 55, "Duplicate prompt texts found"

    required_keys = {"id", "text", "task_type", "language", "expected_tier", "expected_answer", "marking_notes"}
    for p in all_prompts:
        assert required_keys.issubset(p.keys()), f"Missing keys in {p['id']}"
        assert p["expected_tier"] in VALID_TIERS, f"Bad tier in {p['id']}"
        assert p["language"] in VALID_LANGUAGES, f"Bad language in {p['id']}"
        assert p["text"].strip() and p["expected_answer"].strip() and p["marking_notes"].strip(), f"Empty fields in {p['id']}"

    summarize("Tuning", tuning)
    summarize("Held-out", held_out)
    print("Step 3 validation passed!")


if __name__ == "__main__":
    main()
