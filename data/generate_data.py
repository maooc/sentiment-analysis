import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

positive_words = ['excellent', 'amazing', 'wonderful', 'fantastic', 'great', 'love', 'perfect', 'best', 'awesome', 'brilliant']
negative_words = ['terrible', 'awful', 'horrible', 'worst', 'hate', 'bad', 'poor', 'disappointing', 'waste', 'boring']
neutral_words = ['okay', 'average', 'normal', 'regular', 'standard', 'typical', 'common', 'ordinary', 'moderate', 'fair']

products = ['Product_A', 'Product_B', 'Product_C', 'Product_D', 'Product_E']
categories = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports']

n_samples = 2000

def generate_review(sentiment):
    if sentiment == 'positive':
        words = random.sample(positive_words, random.randint(2, 4)) + random.sample(neutral_words, random.randint(1, 2))
    elif sentiment == 'negative':
        words = random.sample(negative_words, random.randint(2, 4)) + random.sample(neutral_words, random.randint(1, 2))
    else:
        words = random.sample(neutral_words, random.randint(3, 5))
    random.shuffle(words)
    return ' '.join(words) + '.'

def generate_sentiment_score(sentiment):
    if sentiment == 'positive':
        return np.random.uniform(0.6, 1.0)
    elif sentiment == 'negative':
        return np.random.uniform(0.0, 0.4)
    else:
        return np.random.uniform(0.4, 0.6)

sentiments = ['positive', 'negative', 'neutral']
sentiment_weights = [0.4, 0.3, 0.3]

data = []
base_date = datetime(2024, 1, 1)

for i in range(n_samples):
    sentiment = np.random.choice(sentiments, p=sentiment_weights)
    
    review_date = base_date + timedelta(days=random.randint(0, 180))
    
    data.append({
        'review_id': f'R{10000 + i}',
        'product_id': random.choice(products),
        'category': random.choice(categories),
        'user_id': f'U{random.randint(1000, 9999)}',
        'review_text': generate_review(sentiment),
        'rating': random.randint(1, 5),
        'sentiment_score': generate_sentiment_score(sentiment),
        'word_count': random.randint(10, 200),
        'char_count': random.randint(50, 1000),
        'helpful_votes': random.randint(0, 50),
        'total_votes': random.randint(0, 100),
        'verified_purchase': random.choice([True, False]),
        'review_date': review_date.strftime('%Y-%m-%d')
    })

df = pd.DataFrame(data)
df.to_csv('sentiment_data.csv', index=False)
print(f"Generated {n_samples} sentiment analysis records")
print(df.head())
