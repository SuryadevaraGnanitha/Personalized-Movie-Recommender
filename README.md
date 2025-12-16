
# Personalized Movie Recommendation System

## Overview
This repository contains a personalized movie recommendation system. The goal of this project is to predict the rating (on a scale of 0-5) a user will give to a specific movie based on historical data and content features.

The current implementation utilizes Collaborative Filtering (User-Item Ratings) combined with Content-Based Filtering (Movie Genres) to minimize the Root Mean Squared Error (RMSE) of the predictions.

Project Scope
* Objective: Predict personalized 5-star ratings for user-movie pairs.
* Methodology: Custom implementation (libraries like `Surprise` were restricted).
* Metric: Root Mean Squared Error (RMSE).

Dataset
The dataset provided is a rich collection of user ratings and movie metadata. 

Files Used in Current Implementation:
* `train.dat`: Historical user-movie ratings.
* `test.dat`: User-movie pairs requiring prediction.
* `movie_genres.dat`: Genre classifications for the movies.

Additional Data Available for Extension:
I have uploaded the full suite of metadata files. Contributors and developers are encouraged to extend this project by incorporating these additional features to build a more robust Hybrid Recommender System:
* `movie_directors.dat`: Director information.
* `movie_actors.dat`: Cast information and ranking.
* `tags.dat`: Global set of tags.
* `user_taggedmovies.dat`: Tags assigned by specific users.
* `movie_tags.dat`: Aggregated tag counts for movies.

Implementation Details
The core algorithm currently focuses on the relationship between user rating patterns and movie genres. 

1.  Data Preprocessing: Parsing `.dat` files and handling sparse matrices.
2.  Feature Engineering: Encoding genre information and normalizing user rating biases.
3.  Model:Collaborative Filtering via Matrix Factorization (Funk SVD), trained using Stochastic Gradient Descent (SGD) with L2 Regularization to predict latent factor vectors for users and movies.

## Project Structure

src - HW4_final - # Main prediction logic

data- 1. train.dat           # Training data
2. movie_genres.dat    # Genre data

output- 1. Recommendation_prediction_submission.DAT     # Final generated ratings

report : HW4_Report.pdf      # Detailed approach and analysis
