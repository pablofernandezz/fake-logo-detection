# Fake Logo Detection 🔍

> A Machine Learning model built with Julia to identify, classify, and detect altered or counterfeit logos.

## 📖 About The Project

This repository contains the source code for a Machine Learning system designed to detect fake or manipulated logos. Developed as an academic project for the Computer Engineering degree, its primary goal is to process image datasets, train a classification algorithm, and evaluate its performance using standard accuracy metrics.

The project explores the capabilities of the Julia ecosystem for data science and computer vision tasks, focusing on efficient image processing, feature extraction, and model evaluation.

## ✨ Key Features

* **Data Preprocessing:** Image normalization, resizing, and feature extraction for accurate model input.
* **Model Training:** Implementation of a classification algorithm to distinguish between genuine and counterfeit logos.
* **Performance Evaluation:** Generation of accuracy, precision, and recall metrics to assess the model's reliability.
* **Academic Approach:** Clean, documented code focusing on the fundamentals of the Machine Learning pipeline.

## 🛠️ Tech Stack

* **Language:** Julia v1.9+
* **Core Libraries:**
  * `Flux.jl` (Machine Learning model creation and training)
  * `Images.jl` & `ImageMagick.jl` (Image loading, resizing, and processing)
  * `MLDatasets.jl` (Dataset management and splitting)
  * `DataFrames.jl` & `CSV.jl` (Data manipulation and metrics storage)
  * `Plots.jl` (Visualizing training loss and evaluation results)

## 🚀 Getting Started

To get a local copy up and running, follow these simple steps.

### Prerequisites

* [Julia](https://julialang.org/downloads/) (version 1.9 or higher recommended)
* A valid image dataset of genuine and counterfeit logos placed in the `data/` directory.

### Installation

1. Clone the repository:
 ```bash
   git clone https://github.com/pablofernandezz/fake-logo-detection.git
 ```
2.Navigate to the project directory:
```bash
cd fake-logo-detection
```
3. Open the Julia REPL and instantiate the environment to install dependencies:
```Julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```
Usage
To train the model and see the evaluation results, run the main script from your terminal:
```bash
julia src/main.jl
```
Results
The current model achieves the following performance on the testing dataset:
Accuracy: 89.5%
Precision: 88.2%
Recall: 91.0%

Author
Pablo Fernández Martí
LinkedIn: www.linkedin.com/in/pablo-fernandez-marti-526320415
GitHub: @pablofernandezz
