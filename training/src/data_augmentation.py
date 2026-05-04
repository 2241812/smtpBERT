import pandas as pd
import random
import os
from urllib.parse import urlparse, urlunparse

# Common phishing URL manipulation patterns
SUSPICIOUS_SUBDOMAINS = ["login.", "secure.", "verify.", "account-update.", "auth.", "billing."]
SUSPICIOUS_TLDS = [".xyz", ".tk", ".ml", ".ga", ".cf", ".online", ".top"]
SUSPICIOUS_PATHS = ["/login.php", "/verify_account", "/secure/auth", "/signin", "/update-billing"]

def augment_url(url):
    """
    Apply random phishing URL transformations to mimic real-world attacker obfuscation.
    """
    url = str(url).strip()
    # Ensure URL has a scheme for accurate parsing
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
        
    try:
        parsed = urlparse(url)
        if not parsed.netloc:
            return url
            
        # Choose a random augmentation strategy
        choice = random.choice(['subdomain', 'tld', 'path', 'hyphenate'])
        
        if choice == 'subdomain':
            # Prepend a deceptive subdomain
            sub = random.choice(SUSPICIOUS_SUBDOMAINS)
            new_netloc = sub + parsed.netloc
            parsed = parsed._replace(netloc=new_netloc)
            
        elif choice == 'tld':
            # Swap the existing TLD for a cheap/free one commonly used in phishing
            tld = random.choice(SUSPICIOUS_TLDS)
            netloc_parts = parsed.netloc.split('.')
            if len(netloc_parts) > 1:
                netloc_parts[-1] = tld.replace('.', '')
                parsed = parsed._replace(netloc='.'.join(netloc_parts))
                
        elif choice == 'path':
            # Append a highly suspicious directory path
            path = random.choice(SUSPICIOUS_PATHS)
            # Prevent double slashes
            current_path = parsed.path.rstrip('/')
            parsed = parsed._replace(path=current_path + path)
            
        elif choice == 'hyphenate':
            # Replace a dot in the domain with a hyphen (e.g., paypal.com -> paypal-com.secure.com)
            netloc_parts = parsed.netloc.split('.')
            if len(netloc_parts) > 1:
                new_netloc = "-".join(netloc_parts) + random.choice(SUSPICIOUS_TLDS)
                parsed = parsed._replace(netloc=new_netloc)
                
        return urlunparse(parsed)
    except Exception:
        # Fallback to original if parsing fails
        return url

def augment_phishing_samples(df, augmentation_factor=2):
    """
    Augment phishing URLs (label=1) by applying structural mutations.
    """
    augmented_rows = []
    
    for _, row in df.iterrows():
        augmented_rows.append(row.to_dict())
        
        if row.get('label') == 1:
            for _ in range(augmentation_factor - 1):
                new_row = row.copy().to_dict()
                augmented_url = augment_url(new_row['url'])
                new_row['url'] = augmented_url
                augmented_rows.append(new_row)

    augmented_df = pd.DataFrame(augmented_rows)
    augmented_df = augmented_df.sample(frac=1, random_state=42).reset_index(drop=True)
    return augmented_df

def augment_dataset(input_csv, output_csv, augmentation_factor=3):
    """Main function to augment the dataset."""
    print(f"Loading dataset from {input_csv}...")
    df = pd.read_csv(input_csv)
    
    print(f"Original dataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts().sort_index()}")
    
    phishing_count_before = df[df['label'] == 1].shape[0]
    print(f"Phishing samples before augmentation: {phishing_count_before}")
    
    augmented_df = augment_phishing_samples(df, augmentation_factor)
    
    phishing_count_after = augmented_df[augmented_df['label'] == 1].shape[0]
    print(f"Phishing samples after augmentation: {phishing_count_after}")
    print(f"Augmentation multiplier: {phishing_count_after / max(phishing_count_before, 1):.2f}x")
    
    print(f"Augmented dataset shape: {augmented_df.shape}")
    print(f"Saving augmented dataset to {output_csv}...")
    
    augmented_df.to_csv(output_csv, index=False)
    print("Augmentation complete!")

if __name__ == "__main__":
    augment_dataset('train_data.csv', 'augmented_train_data.csv', augmentation_factor=3)