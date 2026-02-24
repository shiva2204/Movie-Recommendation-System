import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# 1. Load Dataset
df = pd.read_csv('tmdb_5000_movies.csv')

# 2. Preprocessing
# We use 'overview' (the plot) to find similarities
df['overview'] = df['overview'].fillna('')

# 3. Vectorization (TF-IDF)
# Converts words into a matrix of importance scores
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['overview'])

# 4. Calculate Similarity
# Linear kernel is faster than cosine_similarity for TF-IDF matrices
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# 5. Recommendation Function
def get_recommendations(title, cosine_sim=cosine_sim):
    # Get index of the movie that matches the title
    try:
        idx = df[df['title'] == title].index[0]
    except IndexError:
        return "Movie not found in database."

    # Get pairwise similarity scores of all movies with that movie
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort the movies based on similarity scores
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get scores of the 5 most similar movies (excluding itself)
    sim_scores = sim_scores[1:6]

    # Get movie indices
    movie_indices = [i[0] for i in sim_scores]

    # Return the top 5 titles
    return df['title'].iloc[movie_indices]

# 6. Test it
print("If you liked 'The Dark Knight Rises', try:")
print(get_recommendations('The Dark Knight Rises'))

print("\nIf you liked 'The Avengers', try:")
print(get_recommendations('The Avengers'))
