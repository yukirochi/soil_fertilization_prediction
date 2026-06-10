WITH raw_data AS (
    SELECT 
    * 
    FROM  
    {{ source('soil_fertile', 'fertile_table') }}
),

cleaned_data AS (
    SELECT 
        N::FLOAT AS N,
        P::FLOAT AS P,
        K::FLOAT AS K,
        OUTPUT::INT AS OUTPUT
    FROM 
        raw_data
)

SELECT 
* 
FROM 
cleaned_data 
WHERE 
N IS NOT NULL AND
P IS NOT NULL AND
K IS NOT NULL AND
OUTPUT IS NOT NULL

