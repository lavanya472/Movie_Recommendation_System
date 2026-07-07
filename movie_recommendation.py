import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("data/movies.csv")

print("\n========== Movie Recommendation System ==========\n")

print("First Five Movies")
print(movies.head())

print("\nDataset Information")
print(movies.info())

print("\nMissing Values")
print(movies.isnull().sum())

movies["combined"] = movies["genre"] + " " + movies["director"]

vectorizer = CountVectorizer()
movie_features = vectorizer.fit_transform(movies["combined"])

similarity_scores = cosine_similarity(movie_features)

movie_name = input("\nEnter Movie Name: ").strip().lower()

movie_titles = movies["title"].str.lower()

if movie_name in movie_titles.values:

    movie_index = movie_titles[movie_titles == movie_name].index[0]

    similar_movies = list(enumerate(similarity_scores[movie_index]))

    similar_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)

    print("\nRecommended Movies:\n")

    count = 1

    for movie in similar_movies[1:6]:
        print(f"{count}. {movies.iloc[movie[0]]['title']}")
        count += 1

else:
    print("\nMovie not found in the dataset.")

print("\nProject Completed Successfully!")