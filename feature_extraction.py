import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
import re

class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Custom Scikit-Learn transformer to extract specific features from email text.
    Extracts:
    - url_count: Number of URLs in the text
    - suspicious_keyword_count: Number of times suspicious words appear
    - length: Character length of the email
    """
    def __init__(self):
        self.suspicious_words = ['urgent', 'password', 'verify', 'account', 'bank', 'login', 'update', 'suspended']

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        # X is expected to be a pandas Series or list of strings
        features = []
        for text in X:
            text_lower = str(text).lower()
            
            # Count URLs using a simple regex
            url_count = len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text_lower))
            
            # Count suspicious keywords
            keyword_count = sum(text_lower.count(word) for word in self.suspicious_words)
            
            # Length of email
            length = len(text_lower)
            
            features.append([url_count, keyword_count, length])
            
        return np.array(features)
