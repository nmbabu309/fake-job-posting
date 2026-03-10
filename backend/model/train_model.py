"""
Fake Internship Poster Detector — UPGRADED Model Training
Pipeline: FeatureUnion [TF-IDF (title) + TF-IDF (body) + Statistical Features]
          → Gradient Boosting Classifier
Fixes: class imbalance, single text blob, no structured features
"""

import os, re, sys, random, warnings, time
import numpy as np
import pandas as pd
import joblib
import nltk

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings('ignore')
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '..', 'data', 'fake_job_postings.csv')
PIPELINE_PATH = os.path.join(BASE_DIR, 'pipeline.pkl')   # full pipeline
MODEL_PATH    = os.path.join(BASE_DIR, 'classifier.pkl') # kept for compatibility
VECTORIZER_PATH = os.path.join(BASE_DIR, 'vectorizer.pkl')

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM TRANSFORMERS
# ─────────────────────────────────────────────────────────────────────────────

class ColumnSelector(BaseEstimator, TransformerMixin):
    """Selects a single column from a DataFrame and returns it as a Series."""
    def __init__(self, col): self.col = col
    def fit(self, X, y=None): return self
    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.col].fillna('').astype(str)
        return X

class StatisticalFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts numerical/statistical features from text that ML models can't
    easily learn from TF-IDF alone.
    """
    def _features(self, text):
        t = str(text)
        tl = t.lower()
        words = t.split()
        sentences = re.split(r'[.!?]+', t)
        sentences = [s for s in sentences if len(s.strip()) > 3]

        caps_words = [w for w in words if w.isupper() and len(w) > 2]
        exclaim_count = t.count('!')
        emoji_count = len(re.findall(r'[\U0001F300-\U0001FFFF🔥🚨⚡💰🌟✅❌⭐]', t))

        has_phone = int(bool(re.search(r'\+?[\d\s\-\(\)]{10,15}', tl)))
        has_whatsapp = int(bool(re.search(r'whatsapp|wa\.me|wa link', tl)))
        has_fee = int(bool(re.search(r'registr\w*\s*fee|security\s*deposit|pay\s*[₹$]\s*\d+|joining\s*fee|processing\s*fee', tl)))
        has_guarantee = int(bool(re.search(r'100%\s*(?:job|placement)|guaranteed\s*(?:job|salary|placement)|assured\s*(?:job|income)', tl)))
        has_urgency = int(bool(re.search(r'urgent(?:ly)?|apply\s*now|limited\s*seats?|hurry|today\s*only|last\s*chance', tl)))
        has_no_exp = int(bool(re.search(r'no\s*experience\s*(?:needed|required)|any\s*graduate|no\s*qualification', tl)))
        has_wfh_highpay = int(bool(re.search(r'work\s*from\s*home.{0,50}[₹$]\s*[2-9]\d{4}|earn.{0,30}home', tl)))
        has_gmail_contact = int(bool(re.search(r'\w+@(?:gmail|yahoo|hotmail|rediffmail)\.com', tl)))
        has_official_portal = int(bool(re.search(r'(?:careers|jobs)\.\w+\.com|internshala|linkedin|unstop|naukri', tl)))
        has_location = int(bool(re.search(r'bangalore|hyderabad|mumbai|chennai|delhi|pune|noida|gurgaon|kolkata', tl)))
        has_deadline = int(bool(re.search(r'(?:last\s*date|deadline|apply\s*by)\s*:?\s*\w+\s+\d{1,2}', tl)))
        has_salary_range = int(bool(re.search(r'[₹$]\s*\d[\d,]*\s*(?:to|-)\s*[₹$]?\s*\d[\d,]*', tl)))

        # Quantitative
        word_count = len(words)
        caps_ratio = len(caps_words) / max(len(words), 1)
        avg_sentence_len = np.mean([len(s.split()) for s in sentences]) if sentences else 0
        unique_ratio = len(set(words)) / max(len(words), 1)

        return [
            word_count, caps_ratio, exclaim_count, emoji_count,
            avg_sentence_len, unique_ratio,
            has_phone, has_whatsapp, has_fee, has_guarantee,
            has_urgency, has_no_exp, has_wfh_highpay, has_gmail_contact,
            has_official_portal, has_location, has_deadline, has_salary_range
        ]

    def fit(self, X, y=None): return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            texts = X['full_text'].fillna('').astype(str).tolist()
        else:
            texts = [str(x) for x in X]
        return np.array([self._features(t) for t in texts], dtype=np.float32)


class BinaryFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts binary dataset columns (only available during training from CSV)."""
    COLS = ['has_company_logo', 'has_questions', 'telecommuting']

    def fit(self, X, y=None): return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            result = []
            for col in self.COLS:
                if col in X.columns:
                    result.append(X[col].fillna(0).astype(float).values)
                else:
                    result.append(np.zeros(len(X)))
            return np.column_stack(result).astype(np.float32)
        else:
            # During inference from raw text, approximate with zeros
            return np.zeros((len(X), len(self.COLS)), dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC DATA (India-specific scam patterns)
# ─────────────────────────────────────────────────────────────────────────────

FAKE_TEMPLATES = [
    "URGENT HIRING! Earn ₹{salary}/month working from home! NO EXPERIENCE NEEDED!! "
    "Limited seats — only {spots} left! Pay ₹{fee} registration fee to confirm your slot. "
    "WhatsApp NOW: +91-{phone}. Guaranteed job after internship! 100% placement assured!",

    "We are hiring for {role} internship. Salary ₹{salary} per month. Work from home. "
    "No qualification required. WhatsApp: +91-{phone}. Registration fee ₹{fee} only. "
    "100% job guarantee after completion!",

    "PART TIME FULL TIME internship available. Earn upto ₹{salary} per month from home. "
    "No experience no qualification required. Send ₹{fee} processing fee via UPI. "
    "WhatsApp: +91-{phone}",

    "Dear candidate, you have been SELECTED for internship. Salary ₹{salary}. Work from home. "
    "To confirm your position deposit ₹{fee} via Paytm to {phone}. Limited offer. Do not miss!",

    "Internship - {role} | Earn ₹{salary}/m | Work from Home | No experience | "
    "Whatsapp only +91-{phone} | Joining fee ₹{fee} | Start immediately | 100% placement",
]

REAL_TEMPLATES = [
    "{company} is hiring {role} Interns for Summer {year}. Location: {location} (On-site). "
    "Duration: {duration}. Stipend: ₹{stipend}/month. Requirements: Pursuing B.Tech/BE in CS or IT, "
    "minimum CGPA of 7.0, knowledge of {skill1} and {skill2}. "
    "Apply via {portal} by {deadline}. No fees required.",

    "Internship Opportunity at {company} | Role: {role} | Location: {location} | "
    "Duration: {duration} | Stipend: ₹{stipend}/month | Eligibility: 3rd/4th year students "
    "with CGPA > 7.0 | Skills: {skill1}, {skill2} | Apply: {portal}",

    "{company} announces internship program for {year}. Role: {role}. "
    "Criteria: Pursuing graduation, minimum 6.5 CGPA. Location: {location}. "
    "Duration: {duration}. Compensation: ₹{stipend}/month + certificate + LOR. "
    "How to apply: Visit {portal} and submit online application. Shortlisted candidates "
    "will be contacted for technical interview. No fees required.",

    "Summer Internship {year} | {company} | {role} | {location} | {duration} | "
    "₹{stipend}/month | Requirements: Final year B.Tech, {skill1}, {skill2} | "
    "Application link: {portal} | Deadline: {deadline} | No registration fee",
]

def gen_fake():
    t = random.choice(FAKE_TEMPLATES)
    return t.format(
        salary=random.choice(['8000','12000','15000','20000','25000','30000','50000']),
        fee=random.choice(['299','399','499','599','999','1499']),
        phone=''.join([str(random.randint(0,9)) for _ in range(10)]),
        role=random.choice(['Data Entry','Digital Marketing','HR','Online Work','Data Analyst']),
        spots=random.choice(['5','8','10','15','20'])
    )

def gen_real():
    t = random.choice(REAL_TEMPLATES)
    return t.format(
        company=random.choice(['Infosys','TCS','Wipro','HCL Technologies','Accenture India',
                               'Amazon India','Microsoft India','Flipkart','Zomato','Razorpay',
                               'Freshworks','Zoho Corporation','Paytm','Swiggy','PhonePe']),
        role=random.choice(['Software Development','Data Science','Machine Learning',
                            'Web Development','Cloud Computing','Backend Development',
                            'Full Stack Development','DevOps','Business Analyst','UI/UX Design']),
        location=random.choice(['Bangalore, Karnataka','Hyderabad, Telangana','Pune, Maharashtra',
                                'Chennai, Tamil Nadu','Mumbai, Maharashtra','Noida, UP','Delhi NCR']),
        duration=random.choice(['2 months','3 months','6 months','May–July 2024','June–August 2024']),
        stipend=random.choice(['5000','8000','10000','12000','15000','18000','20000']),
        skill1=random.choice(['Python','Java','React','Node.js','SQL','Machine Learning','AWS']),
        skill2=random.choice(['JavaScript','Django','Spring Boot','MongoDB','Docker','TableAU']),
        portal=random.choice(['careers.infosys.com','tcs.com/careers','jobs.wipro.com',
                              'LinkedIn.com/jobs','internshala.com','unstop.com']),
        deadline=random.choice(['April 15, 2024','March 31, 2024','May 10, 2024']),
        year=random.choice(['2024','2025']),
    )

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

# ── Sampling config ───────────────────────────────────────────────────────────
MAX_REAL_SAMPLES = 2000   # cap on real (non-fake) rows from Kaggle
#   All fake rows are always kept (866 in EMSCAD)
#   Total training size ≈ 866 fake + MAX_REAL_SAMPLES real + 400 synthetic
#   Ratio ≈ 1:2.3  →  much better than the raw 1:20 imbalance
# ─────────────────────────────────────────────────────────────────────────────

def load_data():
    has_kaggle = os.path.exists(DATA_PATH)

    rows = []
    if has_kaggle:
        print("📂 Loading Kaggle EMSCAD dataset...")
        df = pd.read_csv(DATA_PATH)
        print(f"   Raw records: {len(df)} | Fake: {df.fraudulent.sum()} | Real: {(df.fraudulent==0).sum()}")

        text_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits']
        for c in text_cols:
            if c not in df.columns: df[c] = ''
        df['full_text'] = df[text_cols].fillna('').agg(' '.join, axis=1)

        for c in ['has_company_logo', 'has_questions', 'telecommuting']:
            if c not in df.columns: df[c] = 0

        keep = ['full_text', 'fraudulent', 'has_company_logo', 'has_questions', 'telecommuting']
        df = df[keep].rename(columns={'fraudulent': 'label'})
        df = df[df['full_text'].str.strip().str.len() > 10].dropna(subset=['full_text'])

        # ── Stratified sampling: keep ALL fakes, cap real rows ────────────
        fake_df = df[df.label == 1]                                      # all 866
        real_df = df[df.label == 0].sample(
            n=min(MAX_REAL_SAMPLES, len(df[df.label == 0])),
            random_state=42
        )
        df = pd.concat([fake_df, real_df], ignore_index=True)
        print(f"   After sampling → Fake: {len(fake_df)} | Real: {len(real_df)} "
              f"| Ratio: 1:{len(real_df)//max(len(fake_df),1)}")
        rows.append(df)
    else:
        print("⚠️  Kaggle dataset not found — using synthetic only")

    # India-specific synthetic augmentation
    n = 400
    print(f"🧪 Generating {n} synthetic India-specific samples...")
    synth = pd.DataFrame({
        'full_text':        [gen_fake() for _ in range(n//2)] + [gen_real() for _ in range(n//2)],
        'label':            [1]*(n//2) + [0]*(n//2),
        'has_company_logo': [0]*(n//2) + [1]*(n//2),
        'has_questions':    [0]*(n//2) + [1]*(n//2),
        'telecommuting':    [1]*(n//2) + [0]*(n//2),
    })
    rows.append(synth)

    final = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"✅ Final dataset: {len(final)} samples | "
          f"Fake: {final.label.sum()} | Real: {(final.label==0).sum()}")
    return final

# ─────────────────────────────────────────────────────────────────────────────
# BUILD PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def build_pipeline():
    """
    Feature streams:
      1) Word TF-IDF  (5k features, n-gram 1-2)
      2) Char TF-IDF  (1.5k features, catches EARN!!! patterns)
      3) 18 statistical features
      4) 3 binary dataset columns
    → HistGradientBoostingClassifier
       * Histogram-based → 10-20x faster than GradientBoosting
       * Supports class_weight='balanced' natively
       * No need to convert sparse to dense (.toarray() not needed)
    """
    tfidf_word = Pipeline([
        ('sel', ColumnSelector('full_text')),
        ('vec', TfidfVectorizer(
            max_features=5000, ngram_range=(1, 2),
            stop_words='english', sublinear_tf=True,
            strip_accents='unicode'
        ))
    ])

    tfidf_char = Pipeline([
        ('sel', ColumnSelector('full_text')),
        ('vec', TfidfVectorizer(
            analyzer='char_wb', max_features=1500, ngram_range=(3, 5),
            sublinear_tf=True
        ))
    ])

    clf = HistGradientBoostingClassifier(
        max_iter=150,           # equivalent to n_estimators
        max_depth=5,
        learning_rate=0.1,
        class_weight='balanced', # handles imbalance natively
        min_samples_leaf=5,
        random_state=42,
        verbose=1               # prints progress every iteration
    )

    return tfidf_word, tfidf_char, clf

# ─────────────────────────────────────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────────────────────────────────────

def train():
    print("\n" + "="*62)
    print("  FAKE INTERNSHIP DETECTOR — UPGRADED MODEL TRAINING")
    print("="*62 + "\n")

    df = load_data()
    X = df.drop('label', axis=1)
    y = df['label'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n🔧 Building feature extraction pipeline...")
    tfidf_word, tfidf_char, clf = build_pipeline()
    stat_extractor = StatisticalFeatureExtractor()
    bin_extractor  = BinaryFeatureExtractor()

    print("🔢 Fitting TF-IDF vectorizers (word n-grams + char n-grams)...")
    X_train_tfidf_w = tfidf_word.fit_transform(X_train)
    X_test_tfidf_w  = tfidf_word.transform(X_test)
    print(f"   Word TF-IDF: {X_train_tfidf_w.shape[1]} features")

    X_train_tfidf_c = tfidf_char.fit_transform(X_train)
    X_test_tfidf_c  = tfidf_char.transform(X_test)
    print(f"   Char TF-IDF: {X_train_tfidf_c.shape[1]} features")

    print("📐 Extracting 18 statistical + 3 binary features...")
    X_train_stat = csr_matrix(stat_extractor.fit_transform(X_train))
    X_test_stat  = csr_matrix(stat_extractor.transform(X_test))
    X_train_bin  = csr_matrix(bin_extractor.fit_transform(X_train))
    X_test_bin   = csr_matrix(bin_extractor.transform(X_test))

    # Stack — keep as sparse, no .toarray() needed!
    X_train_all = hstack([X_train_tfidf_w, X_train_tfidf_c, X_train_stat, X_train_bin])
    X_test_all  = hstack([X_test_tfidf_w,  X_test_tfidf_c,  X_test_stat,  X_test_bin])
    total_features = X_train_all.shape[1]

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    print(f"⚖️  Training set — Real: {n_neg} | Fake: {n_pos} | Total features: {total_features}")
    print("🚀 Training HistGradientBoosting (fast histogram-based)...")
    print("   Progress (one dot per iteration, 150 total):")

    t0 = time.time()
    # HistGBT needs dense — but with 2600 samples this is only ~68MB, fast!
    X_train_dense = X_train_all.toarray()
    X_test_dense  = X_test_all.toarray()
    clf.fit(X_train_dense, y_train)
    elapsed = time.time() - t0
    print(f"\n   ✅ Training done in {elapsed:.1f}s")

    y_pred  = clf.predict(X_test_dense)
    y_proba = clf.predict_proba(X_test_dense)[:, 1]

    print("\n" + "="*62)
    print("  EVALUATION RESULTS")
    print("="*62)
    print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))
    auc = roc_auc_score(y_test, y_proba)
    print(f"  ROC-AUC Score  : {auc:.4f}")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion Matrix:")
    print(f"    TN (Real→Real): {cm[0,0]}   FP (Real→Fake): {cm[0,1]}")
    print(f"    FN (Fake→Real): {cm[1,0]}   TP (Fake→Fake): {cm[1,1]}")

    # Quick LR benchmark for comparison
    lr = LogisticRegression(max_iter=500, class_weight='balanced', random_state=42)
    lr.fit(X_train_all, y_train)
    lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test_all)[:, 1])
    print(f"  Logistic Regression AUC (baseline): {lr_auc:.4f}")
    print(f"  HistGBT improvement over LR: +{(auc - lr_auc)*100:.1f}%")

    # Save
    print("\n💾 Saving model bundle...")
    bundle = {
        'tfidf_word':     tfidf_word,
        'tfidf_char':     tfidf_char,
        'stat_extractor': stat_extractor,
        'bin_extractor':  bin_extractor,
        'classifier':     clf,
        'version':        '2.0'
    }
    joblib.dump(bundle, PIPELINE_PATH)
    joblib.dump(clf,    MODEL_PATH)        # backward compat
    joblib.dump(tfidf_word.named_steps['vec'], VECTORIZER_PATH)

    print(f"   ✅ pipeline.pkl — {os.path.getsize(PIPELINE_PATH)//1024} KB")
    print("\n🎉 Training complete! Run `python app.py` to start the server.\n")

if __name__ == '__main__':
    train()
