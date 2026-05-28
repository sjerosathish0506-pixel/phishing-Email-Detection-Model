import pandas as pd
import random

def generate_synthetic_data(num_samples=1000):
    """
    Generates a synthetic dataset of phishing and safe emails.
    """
    data = []
    
    phishing_templates = [
        "Urgent! Your account has been compromised. Please verify your password at http://secure-update-login.com immediately.",
        "Bank alert: We noticed unusual activity. Click here to confirm your identity: http://verify-bank-acc.net.",
        "You have won a lottery! Claim your prize now by sending us your details.",
        "Action required: Update your payment information to avoid service suspension. http://update-billing-info.org",
        "Dear customer, your invoice is attached. Please review the document to avoid late fees.",
        "Your password will expire in 24 hours. Click this link http://reset-password-portal.com to keep your current password."
    ]
    
    safe_templates = [
        "Hi team, just a reminder about our meeting tomorrow at 10 AM.",
        "Here is the report you requested. Let me know if you need any revisions.",
        "Thanks for reaching out! We will look into this and get back to you shortly.",
        "Are we still on for lunch today? Let me know what time works best for you.",
        "I have reviewed the code and left some comments on the pull request. Looks good overall.",
        "Please find attached the weekly newsletter. Have a great weekend!"
    ]

    for _ in range(num_samples):
        if random.random() > 0.5:
            # Phishing
            text = random.choice(phishing_templates)
            # Randomly add more spammy words to some
            if random.random() > 0.5:
                text += " URGENT! DO NOT IGNORE!"
            data.append({'text': text, 'label': 1})
        else:
            # Safe
            text = random.choice(safe_templates)
            if random.random() > 0.5:
                text += " Best regards, John."
            data.append({'text': text, 'label': 0})
            
    df = pd.DataFrame(data)
    
    # Shuffle dataset
    df = df.sample(frac=1).reset_index(drop=True)
    return df

if __name__ == "__main__":
    df = generate_synthetic_data(10)
    print("Sample generated data:")
    print(df.head())
