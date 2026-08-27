## Pricing Strategy Simulator


It is a data-driven web application built to simulate, evaluate, and visualize dynamic pricing strategies based on historical transaction of data and machine learning logic.


## Access the Live App Here

https://pricing-strategy-simulator-9jq7gz3dam9j4gsfpualvk.streamlit.app/


## Problem Statement


Determining optimal pricing in retail and e-commerce is notoriously difficult. Static pricing models fail to account for:


* Price elasticity of demand across different product tiers.

  
* Customer segment sensitivity to sudden price shifts.

  
* Revenue loss from sub-optimal discounts or aggressive markup strategies.

## Goal: Build a transparent, interactive tool that allows business analysts and product managers to experiment with price points, forecast demand responses, and optimize overall margins without risking live revenue.

---

## Approach & Solution Architecture

1. **Data Preprocessing & Feature Engineering:** Cleaned transaction logs (`Retail_data.csv`) and aggregated weekly performance metrics (`agg_weekly.csv`) to capture demand patterns.
2. **Elasticity Modeling:** Leveraged regression logic in Jupyter Notebook (`PRICE.ipynb`) to estimate price elasticity coefficients per product category.
3. **Interactive Simulation Engine:** Built a lightweight Streamlit interface (`streamlit_app.py`) that accepts user-defined price adjustments and dynamically projects expected volume and revenue output.

---

##  Tradeoffs & Design Choices

* **Simulated vs. Real-Time Demand Data:** 
  * *Tradeoff:* Used static weekly aggregates over a live database connection.
  * *Why:* Prioritized rapid client-side rendering speed and zero cloud backend overhead for the demo deployment.
* **Streamlit Framework vs. React/Flask Stack:**
  * *Tradeoff:* Less customizable styling and complex state management limitations.
  * *Why:* Allowed rapid prototyping and tight integration with Python’s data science stack (`pandas`, `numpy`).
* **Linear Elasticity Model vs. Deep Learning:**
  * *Tradeoff:* Simplifies edge cases where customer demand curve non-linearities occur.
  * *Why:* Provides full business interpretability, predictable outcomes, and instant inference times.

---

##  Local Setup & Running Instructions

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Riksheta/Pricing-Strategy-Simulator.git](https://github.com/Riksheta/Pricing-Strategy-Simulator.git)
   cd Pricing-Strategy-Simulator
