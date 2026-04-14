import pandas as pd
from src.analyzer import (
    load_sentiment_data,
    calculate_sentiment_metrics,
    analyze_text_features,
    calculate_product_sentiment_scores,
    analyze_temporal_sentiment,
    calculate_sentiment_volatility,
    analyze_category_sentiment,
    calculate_user_sentiment_profile,
    identify_sentiment_outliers,
    calculate_sentiment_trend,
    analyze_verified_impact,
    generate_sentiment_report
)
from src.visualizer import create_sentiment_visualization, create_temporal_visualization

def main():
    print("Loading sentiment data...")
    df = load_sentiment_data()
    
    print("Calculating sentiment metrics...")
    df = calculate_sentiment_metrics(df)
    
    print("Analyzing text features...")
    df = analyze_text_features(df)
    
    print("Calculating product sentiment scores...")
    product_scores = calculate_product_sentiment_scores(df)
    print("\nProduct Sentiment Scores:")
    print(product_scores.head())
    
    print("\nAnalyzing temporal sentiment...")
    monthly_sentiment = analyze_temporal_sentiment(df)
    print("\nMonthly Sentiment Analysis:")
    print(monthly_sentiment.head())
    
    print("\nCalculating sentiment volatility...")
    volatility = calculate_sentiment_volatility(df)
    print("\nSentiment Volatility:")
    print(volatility.head())
    
    print("\nAnalyzing category sentiment...")
    category_stats = analyze_category_sentiment(df)
    print("\nCategory Statistics:")
    print(category_stats)
    
    print("\nCalculating user sentiment profiles...")
    user_profiles = calculate_user_sentiment_profile(df)
    print("\nUser Profiles (top 10):")
    print(user_profiles.head(10))
    
    print("\nIdentifying sentiment outliers...")
    df = identify_sentiment_outliers(df)
    outlier_count = df['is_combined_outlier'].sum()
    print(f"Found {outlier_count} combined outliers")
    
    print("\nCalculating sentiment trends...")
    trends = calculate_sentiment_trend(df)
    print("\nSentiment Trends:")
    print(trends)
    
    print("\nAnalyzing verified purchase impact...")
    verified_stats = analyze_verified_impact(df)
    print("\nVerified Purchase Statistics:")
    print(verified_stats)
    
    print("\nGenerating sentiment report...")
    report = generate_sentiment_report(df)
    print("\nSentiment Report:")
    for key, value in report.items():
        print(f"  {key}: {value}")
    
    print("\nCreating visualizations...")
    create_sentiment_visualization(df, product_scores)
    create_temporal_visualization(monthly_sentiment)
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
