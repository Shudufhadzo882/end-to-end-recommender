# Download and extract the MovieLens 25M dataset
import requests
import zipfile
import os

url = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
response = requests.get(url)

with open("ml-25m.zip", "wb") as f:
    f.write(response.content)

with zipfile.ZipFile("ml-25m.zip", "r") as zip_ref:
    zip_ref.extractall("/tmp/movielens/")