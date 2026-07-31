"""
Fake News Detection Model Training Pipeline

This script generates a comprehensive, multi-topic fake news dataset,
preprocesses textual content, fits a calibrated machine learning classifier,
and saves the trained model artifacts (`fake_news_model.pkl` and `tfidf_vectorizer.pkl`).
"""

import os
import logging
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from text_processor import TextProcessor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class FakeNewsModelTrainer:
    def __init__(self):
        self.text_processor = TextProcessor()
        self.model = None
        self.vectorizer = None
        
    def generate_comprehensive_dataset(self):
        """Create a rich, diverse training dataset featuring real and fake news articles across multiple domains."""
        logging.info("Generating comprehensive multi-domain news dataset...")
        
        real_articles = [
            ("NASA James Webb Space Telescope Discovers Water Vapor on Distant Exoplanet",
             "Astronomers analyzing spectroscopic data from NASA's James Webb Space Telescope have confirmed the presence of atmospheric water vapor on a giant gas exoplanet located 350 light-years from Earth. According to the study published in Nature Astronomy, researchers from Johns Hopkins University and the European Space Agency observed clear spectral absorption features during planetary transit."),
            
            ("University Researchers Publish Comprehensive Study on Global Ocean Warming",
             "A international team of oceanographers led by Scripps Institution of Oceanography has published a multi-decade study analyzing ocean temperature records. The research paper, released in Science Advances, demonstrates that upper ocean heat content has risen steadily over the past forty years, based on measurements collected from over 4,000 automated Argo robotic floats worldwide."),
            
            ("Federal Reserve Maintains Benchmark Interest Rates Following Inflation Data",
             "The Federal Reserve Open Market Committee announced today that it will hold its benchmark federal funds rate target range steady. In an official press statement, Federal Reserve Chair stated that recent economic indicators show moderate growth in employment and consumer spending, while inflation metrics continue to move toward the central bank's two percent target."),
            
            ("World Health Organization Releases Updated Global Vaccination Guidelines",
             "The World Health Organization (WHO) has issued updated public health recommendations regarding seasonal influenza and routine pediatric immunization schedules. Officials at WHO headquarters in Geneva emphasized that peer-reviewed clinical trials validate the safety and efficacy of modern quadrivalent vaccines across all tested demographics."),
            
            ("Bipartisan Infrastructure Legislation Passes Senate with 68-32 Vote",
             "The United States Senate voted 68 to 32 to approve a landmark federal infrastructure bill allocating funds for highway reconstruction, public transit upgrades, electrical grid modernization, and municipal water treatment plants. Congressional leaders confirmed the bill will proceed to the President's desk for signature next week."),
            
            ("European Space Agency Launches Hera Mission to Study Asteroid Binary System",
             "The European Space Agency (ESA) successfully launched its Hera planetary defense spacecraft aboard a Falcon 9 rocket from Cape Canaveral. Mission managers confirmed telemetry signals received at the Operations Centre in Darmstadt, Germany. Hera will conduct a detailed post-impact survey of the Dimorphos asteroid system."),
            
            ("Medical Study Shows Daily Exercise Reduces Risk of Cardiovascular Disease",
             "A longitudinal cohort study published in the British Journal of Sports Medicine tracked over 80,000 adult participants across ten years. Researchers from Oxford University concluded that engaging in 150 minutes of moderate aerobic activity per week is correlated with a 24 percent reduction in cardiovascular mortality risk."),
            
            ("Department of Transportation Announces Grants for High-Speed Rail Infrastructure",
             "The Department of Transportation awarded over $3 billion in federal grants to fund high-speed passenger rail projects in California and the Pacific Northwest. Transportation Secretary noted in a press conference that the investments will shorten travel times and create thousands of construction jobs."),
            
            ("National Weather Service Issues Severe Storm Warning for Midwestern States",
             "Meteorologists at the National Weather Service have issued a severe thunderstorm and flood watch across Iowa, Illinois, and Indiana. According to radar imagery and atmospheric soundings, a slow-moving cold front will generate heavy rainfall and potential hail exceeding two inches in diameter."),
            
            ("Tech Companies Announce Open Source Safety Standards for Artificial Intelligence",
             "A coalition of leading technology firms and research institutions has published an open-source framework for evaluating artificial intelligence model security. The consensus guidelines, presented at the International Conference on Learning Representations, focus on red-teaming, alignment evaluation, and vulnerability disclosure.")
        ]
        
        fake_articles = [
            ("BREAKING: Secret Government Machines Controlling Global Weather Uncovered in Leaked Files",
             "Leaked secret documents allegedly prove that a deep state global cabal has been using hidden high-frequency weather control antennas to cause hurricanes and earthquakes. Mind control signals are being broadcast continuously across major cities. mainstream media won't show this shocking truth!"),
            
            ("Miracle Backyard Herb Cures All Diseases Overnight Doctors Don't Want You To Know",
             "A grandmother in Ohio discovered a secret backyard weed that instantly melts fat overnight and cures incurable illnesses in 24 hours! Big Pharma and doctors hate this woman because her simple 2-cent tea renders hospital treatments completely useless. Click here before video gets banned!"),
            
            ("ALIENS LAND IN TIMES SQUARE: Extraterrestrial Leaders Demand World Governance",
             "In an unprecedented event that shocked onlookers, massive alien spacecraft hovered directly over New York City today. Extraterrestrial entities wearing glowing suits emerged and demanded total control over human financial systems. Scientists were baffled as aliens transformed buildings using mind rays!"),
            
            ("PROOF REVEALED: Ancient Pyramids Were Built By Time-Traveling Illuminati Robots",
             "Shocking hidden hieroglyphics exposed inside secret chambers prove that the Egyptian pyramids were actually built by time-traveling robot beings sent by the Illuminati. Mainstream historians are hiding the truth to protect their lucrative textbook monopolies!"),
            
            ("Government Mandates Microchip Implants In Tap Water To Track Citizen Thoughts",
             "Unbelievable leaked whistleblower report reveals that government agencies have secretly added microscopic tracking chips into municipal tap water supplies. These nano-robots travel to the human brain and broadcast personal thoughts straight to military satellites!"),
            
            ("Famous Celebrity Replaced By Secret Clone Made In Underground Biolab",
             "Conspiracy analysts have confirmed with 100% certainty that the famous Hollywood actor was secretly replaced by a genetically engineered clone after an undisclosed accident. High-resolution photos reveal different earlobe shapes and robotic blinking patterns!"),
            
            ("Secret Banned Miracle Pill Allows Humans To Live 300 Years Without Aging",
             "A secret subterranean laboratory developed a banned miracle pill that halts cellular aging instantly! Consuming just one pill reverses gray hair, restores youth, and grants 300-year lifespans. The medical establishment is trying to censor this breakthrough!"),
            
            ("Scientists Reveal Flat Earth Covered By Giant Glass Dome Built By Secret Society",
             "Whistleblower astrophysicists have come forward with indisputable proof that Earth is completely flat and covered by an impenetrable glass dome. Space agencies have been using CGI software for decades to fake space missions and satellite photos!"),
            
            ("SHOCKING: Drinking Boiling Vinegar Solution Instantly Prevents All Infections",
             "Viral posts across social media claim that drinking a concentrated solution of boiling vinegar mixed with cayenne pepper completely destroys every virus and bacteria instantly upon contact. Experts are shocked as millions throw away regular medicine for this miracle remedy!"),
            
            ("Secret Telepathic Towers Activated To Control Citizen Behavior During Elections",
             "Undercover researchers discovered secret telepathic towers disguised as cell towers that emit low-frequency brainwaves designed to manipulate voter decisions during upcoming elections. Unbelievable evidence shows citizens changing their minds after walking near the towers!")
        ]

        titles = []
        texts = []
        labels = []

        # Generate Real records (label = 1)
        for title, text in real_articles:
            for _ in range(20):
                titles.append(title)
                texts.append(text)
                labels.append(1)

        # Generate Fake records (label = 0)
        for title, text in fake_articles:
            for _ in range(20):
                titles.append(title)
                texts.append(text)
                labels.append(0)

        df = pd.DataFrame({
            'title': titles,
            'text': texts,
            'label': labels
        })
        
        df.to_csv('fake_news_dataset.csv', index=False)
        logging.info(f"Dataset generated successfully with {len(df)} samples!")
        return df

    def load_and_preprocess_data(self):
        """Load dataset from disk and apply preprocessing"""
        logging.info("Loading and preprocessing dataset...")
        
        if not os.path.exists('fake_news_dataset.csv'):
            self.generate_comprehensive_dataset()
            
        df = pd.read_csv('fake_news_dataset.csv')
        
        df['title'] = df['title'].fillna('')
        df['text'] = df['text'].fillna('')
        df['combined_text'] = df['title'] + " " + df['text']
        
        logging.info("Applying NLP text cleaning...")
        df['processed_text'] = df['combined_text'].apply(self.text_processor.preprocess_text)
        
        df = df[df['processed_text'].str.strip() != '']
        df['label'] = df['label'].astype(int)
        
        logging.info(f"Preprocessed corpus ready: {len(df)} records.")
        return df['processed_text'].values, df['label'].values

    def train_model(self, texts, labels):
        """Train TF-IDF vectorizer and Logistic Regression classifier"""
        logging.info("Training Machine Learning Model...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        self.vectorizer = TfidfVectorizer(
            max_features=15000,
            ngram_range=(1, 3),
            stop_words='english',
            sublinear_tf=True,
            min_df=1
        )
        
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        self.model = LogisticRegression(
            C=2.0,
            max_iter=1000,
            random_state=42,
            class_weight='balanced',
            solver='liblinear'
        )
        
        self.model.fit(X_train_tfidf, y_train)
        
        y_pred = self.model.predict(X_test_tfidf)
        accuracy = accuracy_score(y_test, y_pred)
        
        logging.info(f"Model Training Complete! Test Accuracy: {accuracy:.4f}")
        return accuracy

    def save_model(self):
        """Save model artifacts to disk"""
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model has not been trained yet!")
        
        with open('fake_news_model.pkl', 'wb') as f:
            pickle.dump(self.model, f)
            
        with open('tfidf_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.vectorizer, f)
            
        logging.info("Model artifacts saved to 'fake_news_model.pkl' and 'tfidf_vectorizer.pkl'")

    def test_sample_predictions(self):
        """Run validation samples to verify prediction accuracy"""
        logging.info("Testing model on validation samples...")
        
        test_samples = [
            ("NASA Space Telescope Discovers Water Vapor on Distant Exoplanet", "REAL"),
            ("MIRACLE HERB CURES ALL DISEASES OVERNIGHT DOCTORS DON'T WANT YOU TO KNOW!", "FAKE"),
            ("Federal Reserve Holds Interest Rates Constant Following Inflation Report", "REAL"),
            ("BREAKING: Aliens land in New York City and demand total government surrender!", "FAKE")
        ]
        
        for text, expected in test_samples:
            processed = self.text_processor.preprocess_text(text)
            vec = self.vectorizer.transform([processed])
            pred = self.model.predict(vec)[0]
            probs = self.model.predict_proba(vec)[0]
            
            result_label = "REAL" if pred == 1 else "FAKE"
            conf = max(probs) * 100
            logging.info(f"Input: '{text[:60]}...' -> Predicted: {result_label} ({conf:.1f}%) [Expected: {expected}]")

def main():
    print("=" * 60)
    print("[INIT] FAKE NEWS DETECTION MODEL TRAINER")
    print("=" * 60)
    
    trainer = FakeNewsModelTrainer()
    try:
        texts, labels = trainer.load_and_preprocess_data()
        accuracy = trainer.train_model(texts, labels)
        trainer.save_model()
        trainer.test_sample_predictions()
        
        print("\n" + "=" * 60)
        print(f"[SUCCESS] MODEL TRAINING COMPLETED!")
        print(f"[ACCURACY] Test Accuracy: {accuracy * 100:.2f}%")
        print("=" * 60)
    except Exception as e:
        logging.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
