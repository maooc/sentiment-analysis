import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def create_sentiment_visualization(df, product_scores):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    sentiment_counts = df['sentiment_category'].value_counts()
    ax1.bar(sentiment_counts.index, sentiment_counts.values, color=['green', 'gray', 'red'])
    ax1.set_title('Sentiment Distribution')
    ax1.set_xlabel('Sentiment Category')
    ax1.set_ylabel('Count')
    
    ax2 = axes[0, 1]
    ax2.hist(df['sentiment_score'], bins=30, edgecolor='black', alpha=0.7)
    ax2.set_title('Sentiment Score Distribution')
    ax2.set_xlabel('Sentiment Score')
    ax2.set_ylabel('Frequency')
    
    ax3 = axes[1, 0]
    category_sentiment = df.groupby('category')['sentiment_score'].mean().sort_values()
    ax3.barh(category_sentiment.index, category_sentiment.values)
    ax3.set_title('Average Sentiment by Category')
    ax3.set_xlabel('Average Sentiment Score')
    
    ax4 = axes[1, 1]
    ax4.scatter(product_scores['avg_rating'], product_scores['avg_sentiment'], alpha=0.6)
    ax4.set_title('Rating vs Sentiment Score')
    ax4.set_xlabel('Average Rating')
    ax4.set_ylabel('Average Sentiment')
    
    plt.tight_layout()
    plt.savefig('sentiment_analysis.png', dpi=150)
    plt.close()
    
    print("Visualization saved to sentiment_analysis.png")

def create_temporal_visualization(monthly_sentiment):
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for product_id in monthly_sentiment['product_id'].unique()[:5]:
        product_data = monthly_sentiment[monthly_sentiment['product_id'] == product_id]
        ax.plot(product_data['month'], product_data['avg_sentiment'], 
                marker='o', label=product_id)
    
    ax.set_title('Sentiment Trends Over Time')
    ax.set_xlabel('Month')
    ax.set_ylabel('Average Sentiment')
    ax.legend()
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('sentiment_trends.png', dpi=150)
    plt.close()
    
    print("Temporal visualization saved to sentiment_trends.png")
