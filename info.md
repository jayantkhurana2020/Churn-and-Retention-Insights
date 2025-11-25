# Churn-and-Retention-Insights
Predict churn, identify at-risk customers, and recommend actions to boost retention and loyalty.

How to Run this in Your Local
- Run the following commands

## create their own venv (everyone builds their own)
`python3 -m venv .venv`

`source .venv/bin/activate`   # mac/linux

`.venv\Scripts\activate`    # windows

## Install dependencies
`pip install --upgrade pip`
`pip install -r requirements.txt`

## scored_customers.csv file explained
1. churn_probability

    - The raw probability (0–1) predicted by the logistic regression model.
    - Meaning: how likely this customer is to churn, as estimated by the model.
    - Example: 0.72 → about a 72% chance the model thinks they will stop engaging.

2. risk_tier

    - Buckets customers into Low / Medium / High risk based on global percentiles (across the entire dataset).
    - Uses the 33rd and 66th percentiles of all scores.
    - Meaning: how risky they are compared to everyone (all markets combined).
    - Example: If risk_tier = High, this customer is in the top ~1/3 riskiest users globally.

3. country

    - Country assigned to each customer (from dataset).
    - Meaning: market segment used for local calibration.
    - Example: IN, US, SG.

4. local_risk_tier

    - Buckets customers into Low / Medium / High within their own country.
    - Each country uses its own 33rd and 66th percentiles.
    - Meaning: relative risk compared to peers in the same country.
    - Example: In India, a user with 0.55 probability might be “Medium,” but in the US (where scores are lower overall), 0.55 might be “High.”

5. mu_country

    - The average churn probability of that customer’s country.
    - Meaning: the baseline risk level in that country.
    - Example: If mu_country = 0.40, the typical US customer has a 40% churn probability.

6. sigma_country

    - The standard deviation of churn probabilities in that country.
    - Meaning: how spread-out churn risk is in that market.
    - Example: If sigma_country = 0.10, most US customers are within ±0.10 of the mean (0.30–0.50).

7. global_norm_score

    - The z-score
    - Meaning: how many standard deviations above/below the country average this customer is.
    - Example:
        - +1.5 → much riskier than their peers in that country.
        - -0.8 → safer than their peers in that country.
        - This is what allows apples-to-apples comparison across countries.

## Features to consider :- 

1) Recency & activity

    - days_since_last_visit ← “customer not active lately”
    - days_since_last_strong_intent (e.g., checked slot, started checkout)
    - recent_intent_without_booking (binary within 7–14 days) ← “browsed and never came back”
    - visits_7d, visits_30d, avg_session_duration_30d, bounce_rate_30d

2) Browsing psychology from logs 

    - category_hopping_rate (number of categories visited per session)
    - price_filter_usage_rate (uses price filters or sorts by lowest price)
    - deep_slot_scroll_count (scroll to late time slots → flexibility vs constraint)
    - stylist_profile_views & review_reads (trust-seeking)
    - personas (unsupervised): cluster on pagepaths: Bargain Seeker, Indecisive Scanner, Loyal Repeater, Location-Locked, Time-Constrained. Encode persona as one-hot feature.

3) Value & tenure

    - customer_ltv_gross and customer_margin_to_date ← “total revenue”
    - tenure_days / months_since_first_seen ← “with us long or short period”
    - repeat_bookings_count, avg_days_between_bookings

4) Price sensitivity & discount response 

    - discount_exposed_30d, discount_redeemed_30d, redeem_rate
    - price_delta_from_median_service (how expensive their viewed services are vs median)
    - conversion_with_discount vs without_discount (if any data; else simulate for demo)

5) Supply–demand & friction

    - slot_availability_match_rate (how often a slot was available when they checked)
    - distance_km_to_provider or travel_time_minutes
    - payment_failures_90d, no_show_count_180d, cancel_count_180d
    - time_to_first_available_slot_minutes (long → dropoff)

6) Trust & content

    - avg_rating_of_viewed_providers, review_content_reads
    - returned_after_low_rating_experience (indicator)

7) Temporal & channel

    - preferred_day_of_week, preferred_hour_of_day
    - channel_engagement (email_opens, push_clicks, WhatsApp replies)
    - Keep the first iteration to ~40 features to avoid overfitting and to keep LR coefficients interpretable.