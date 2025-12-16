{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "7d909826-65eb-4a96-a755-323d251f1669",
   "metadata": {},
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "import pandas as pd\n",
    "from scipy.sparse import csr_matrix\n",
    "from sklearn.decomposition import TruncatedSVD\n",
    "from sklearn.metrics import mean_squared_error\n",
    "import matplotlib.pyplot as plt\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "\n",
    "GENRE_FILE = 'movie_genres.dat'\n",
    "OUTPUT_FILE = 'recommendations_prediction_submission.dat'\n",
    "np.random.seed(42)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "fb9e1ff8-4965-474b-b845-be3bf91d8b51",
   "metadata": {},
   "outputs": [],
   "source": [
    "train_df = pd.read_csv('train.dat', sep=' ',skiprows=1, header=None, names=['userID', 'movieID', 'rating'])\n",
    "test_df = pd.read_csv('test.dat', sep=' ',skiprows=1, header=None, names=['userID', 'movieID'])"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "1aae17eb-eb44-4ad9-bcc1-0ca784d1d3f8",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Train data: 641699 rows\n",
      "Test data: 71299 rows\n"
     ]
    },
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>userID</th>\n",
       "      <th>movieID</th>\n",
       "      <th>rating</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>75</td>\n",
       "      <td>3</td>\n",
       "      <td>1.0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>75</td>\n",
       "      <td>32</td>\n",
       "      <td>4.5</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>75</td>\n",
       "      <td>110</td>\n",
       "      <td>4.0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>75</td>\n",
       "      <td>163</td>\n",
       "      <td>4.0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>75</td>\n",
       "      <td>165</td>\n",
       "      <td>4.5</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "   userID  movieID  rating\n",
       "0      75        3     1.0\n",
       "1      75       32     4.5\n",
       "2      75      110     4.0\n",
       "3      75      163     4.0\n",
       "4      75      165     4.5"
      ]
     },
     "execution_count": 3,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "print(f\"Train data: {len(train_df)} rows\")\n",
    "print(f\"Test data: {len(test_df)} rows\")\n",
    "train_df.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "b53c2aac-3213-49de-bd0f-17961f6e058b",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>userID</th>\n",
       "      <th>movieID</th>\n",
       "      <th>rating</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>count</th>\n",
       "      <td>641699.000000</td>\n",
       "      <td>641699.000000</td>\n",
       "      <td>641699.000000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>mean</th>\n",
       "      <td>35190.817611</td>\n",
       "      <td>8711.467355</td>\n",
       "      <td>3.438622</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>std</th>\n",
       "      <td>20385.025523</td>\n",
       "      <td>14448.660482</td>\n",
       "      <td>1.002247</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>min</th>\n",
       "      <td>75.000000</td>\n",
       "      <td>1.000000</td>\n",
       "      <td>0.500000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>25%</th>\n",
       "      <td>18161.000000</td>\n",
       "      <td>1367.000000</td>\n",
       "      <td>3.000000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>50%</th>\n",
       "      <td>33866.000000</td>\n",
       "      <td>3250.000000</td>\n",
       "      <td>3.500000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>75%</th>\n",
       "      <td>52004.000000</td>\n",
       "      <td>6534.000000</td>\n",
       "      <td>4.000000</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>max</th>\n",
       "      <td>71534.000000</td>\n",
       "      <td>65133.000000</td>\n",
       "      <td>5.000000</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "              userID        movieID         rating\n",
       "count  641699.000000  641699.000000  641699.000000\n",
       "mean    35190.817611    8711.467355       3.438622\n",
       "std     20385.025523   14448.660482       1.002247\n",
       "min        75.000000       1.000000       0.500000\n",
       "25%     18161.000000    1367.000000       3.000000\n",
       "50%     33866.000000    3250.000000       3.500000\n",
       "75%     52004.000000    6534.000000       4.000000\n",
       "max     71534.000000   65133.000000       5.000000"
      ]
     },
     "execution_count": 4,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "train_df.describe()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "82149540-cf96-4d98-9545-40bc97a06312",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>userID</th>\n",
       "      <th>movieID</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>75</td>\n",
       "      <td>653</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>75</td>\n",
       "      <td>1527</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>75</td>\n",
       "      <td>3258</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>75</td>\n",
       "      <td>7007</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>78</td>\n",
       "      <td>82</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "   userID  movieID\n",
       "0      75      653\n",
       "1      75     1527\n",
       "2      75     3258\n",
       "3      75     7007\n",
       "4      78       82"
      ]
     },
     "execution_count": 5,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "test_df.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "16218855-9d74-48a4-8242-c11e587356a3",
   "metadata": {},
   "outputs": [],
   "source": [
    "train_df['rating'] = train_df['rating'].astype(float)\n",
    "users = np.sort(train_df['userID'].unique())\n",
    "movies = np.sort(train_df['movieID'].unique())\n",
    "#mapping to get matrix indices\n",
    "usertoidx = {u:i for i,u in enumerate(users)}\n",
    "movietoidx = {m:i for i,m in enumerate(movies)}\n",
    "userindices = train_df['userID'].map(usertoidx)\n",
    "movieindices = train_df['movieID'].map(movietoidx)\n",
    "ratingvalues = train_df['rating'].values\n",
    "usermoviematrix = csr_matrix((ratingvalues, (userindices, movieindices)), shape=(len(users), len(movies)))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "b58fa0af-9251-4da7-b49a-29dbc29a25e3",
   "metadata": {},
   "outputs": [],
   "source": [
    "globalmean = train_df['rating'].mean()\n",
    "usercounts = train_df.groupby('userID')['rating'].count()\n",
    "moviecounts = train_df.groupby('movieID')['rating'].count()\n",
    "usersums = train_df.groupby('userID')['rating'].sum()\n",
    "moviesums = train_df.groupby('movieID')['rating'].sum()\n",
    "\n",
    "\n",
    "userbias = {}\n",
    "for u in users:\n",
    "    c = usercounts.get(u, 0)\n",
    "    s = usersums.get(u, 0.0)\n",
    "    # damping factor to avoid overfitting\n",
    "    param = 3.0\n",
    "    userbias[u] = (s - globalmean * c) / (c + param)\n",
    "\n",
    "\n",
    "moviebias = {}\n",
    "for m in movies:\n",
    "    c = moviecounts.get(m, 0)\n",
    "    s = moviesums.get(m, 0.0)\n",
    "    param = 3.0\n",
    "    moviebias[m] = (s - globalmean * c) / (c + param)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 8,
   "id": "e1fe5a95-6351-46cb-b38b-59af8a4f59db",
   "metadata": {},
   "outputs": [],
   "source": [
    "def baseline_predict(uids, mids):\n",
    "    preds = np.full(len(uids), globalmean)\n",
    "    for i, (u,m) in enumerate(zip(uids,mids)):\n",
    "        preds[i] = globalmean + userbias.get(u,0.0) + moviebias.get(m,0.0)\n",
    "    return np.clip(preds,0,5)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "56342bd2-59c7-458d-9ce3-5adc8f27fc57",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "0.8023569048577736"
      ]
     },
     "execution_count": 9,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "valsample = train_df.sample(n=30000, random_state=42)\n",
    "valusers = valsample['userID'].values\n",
    "valmovies = valsample['movieID'].values\n",
    "valactual = valsample['rating'].values\n",
    "baseline_preds = baseline_predict(valusers, valmovies)\n",
    "baselinermse = np.sqrt(mean_squared_error(valactual, baseline_preds))\n",
    "baselinermse"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 10,
   "id": "c2ad8c2c-9f45-4f4e-b94c-8025c8c4535d",
   "metadata": {},
   "outputs": [],
   "source": [
    "centered = usermoviematrix.copy()\n",
    "centered.data = centered.data - globalmean #subtracting global mean from centered data for SVD\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "a6e102cf-794e-41d4-9673-bcc8284c25fc",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "[0.781266874260126,\n",
       " 0.701979957942088,\n",
       " 0.578602728209592,\n",
       " 0.4833683918168871,\n",
       " 0.4047759113613692]"
      ]
     },
     "execution_count": 11,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "factorlist = [50, 100, 200, 300, 400]\n",
    "svdmodels = {}\n",
    "svdrmse = []\n",
    "for k in factorlist:\n",
    "    svd = TruncatedSVD(n_components=k, random_state=42)\n",
    "    userfactors = svd.fit_transform(centered)\n",
    "    itemmatrix = svd.components_.T\n",
    "    preds = []\n",
    "    for u,m in zip(valusers,valmovies):\n",
    "        # If a user or movie is new, default to the global mean\n",
    "        if u in usertoidx and m in movietoidx:\n",
    "            preds.append(np.dot(userfactors[usertoidx[u]], itemmatrix[movietoidx[m]]) + globalmean)\n",
    "        else:\n",
    "            preds.append(globalmean)\n",
    "    rmse = np.sqrt(mean_squared_error(valactual, preds))\n",
    "    svdmodels[k] = (userfactors, itemmatrix, rmse)\n",
    "    svdrmse.append(rmse)\n",
    "\n",
    "\n",
    "svdrmse"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 12,
   "id": "9062254b-e4fd-4dfa-b8ff-0f7e51296bdb",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 800x500 with 1 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "plt.figure(figsize=(8,5))\n",
    "plt.plot(factorlist, svdrmse, marker='o', linestyle='-', color='g')\n",
    "plt.xticks(factorlist)\n",
    "plt.xlabel('Number of Latent Factors')\n",
    "plt.ylabel('Validation RMSE')\n",
    "plt.title('SVD Performance: RMSE vs Latent Factors')\n",
    "plt.grid(True)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 13,
   "id": "90a6995a-2b29-4ef8-8b37-d2f85a339554",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      " Best config: 400\n",
      " Validation RMSE: 0.4048\n"
     ]
    }
   ],
   "source": [
    "best_k = factorlist[np.argmin(svdrmse)]\n",
    "best_uf, best_mf, best_rmse = svdmodels[best_k]\n",
    "print(f\" Best config: {best_k}\")\n",
    "print(f\" Validation RMSE: {best_rmse:.4f}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 14,
   "id": "64a9c0f0-7333-431b-a5e7-33398c694510",
   "metadata": {},
   "outputs": [],
   "source": [
    "finalpreds = []\n",
    "for u,m in zip(test_df['userID'].values, test_df['movieID'].values):\n",
    "    if u in usertoidx and m in movietoidx:\n",
    "        ui = usertoidx[u]\n",
    "        mi = movietoidx[m]\n",
    "        pred = globalmean + np.dot(best_uf[ui], best_mf[mi])\n",
    "    else:\n",
    "        pred = globalmean\n",
    "    finalpreds.append(np.clip(pred,0,5))\n",
    "\n",
    "\n",
    "finalpreds = np.array(finalpreds)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 15,
   "id": "8153247e-b9f7-4491-a47a-82c028a17abf",
   "metadata": {},
   "outputs": [],
   "source": [
    "with open(OUTPUT_FILE, 'w') as f:\n",
    "    for p in np.round(finalpreds,1):\n",
    "        f.write(f\"{p:.1f}\\n\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "5b5cf94c-4017-46ef-b600-1264b156257c",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "bda03c72-aae3-4a9b-800f-1af9cb6c3940",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.4"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
