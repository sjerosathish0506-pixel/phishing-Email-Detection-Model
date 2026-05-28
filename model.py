from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from feature_extraction import EmailFeatureExtractor
from sklearn.preprocessing import FunctionTransformer

def build_pipeline():
    """
    Builds the Scikit-Learn pipeline combining custom features and TF-IDF text features.
    """
    # FeatureUnion combines multiple feature extraction mechanisms
    combined_features = FeatureUnion([
        ('custom_features', EmailFeatureExtractor()),
        ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000))
    ])
    
    # Pipeline wraps feature extraction and the classifier
    pipeline = Pipeline([
        ('features', combined_features),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    return pipeline
