# Style example (a different database; do not copy its content)
[0] new_thread | thread 0 | USER: Show me all sales for the West region.
    SQL: SELECT * FROM sales WHERE region = 'West'
    RESULT (412 rows): id | region | year | category | amount | rep
      1. 17 | West | 2023 | Furniture | 830.5 | Dana Ortiz
      ...
[1] refine | thread 0 | USER: Only for 2024.
    SQL: SELECT * FROM sales WHERE region = 'West' AND year = 2024
[2] refine, elliptical | thread 0 | USER: Which of these were over $$500?
    SQL: SELECT * FROM sales WHERE region = 'West' AND year = 2024 AND amount > 500
[3] refine, elliptical | thread 0 | USER: Total them up by product category, biggest first.
    SQL: SELECT category, SUM(amount) FROM sales WHERE region = 'West' AND year = 2024 AND amount > 500 GROUP BY category ORDER BY SUM(amount) DESC
    RESULT (4 rows): category | SUM(amount)
      1. Technology | 48210.0
      2. Furniture | 30115.5
      3. Office Supplies | 12020.0
      4. Appliances | 7400.0
[4] chitchat | USER: Wow, tech is way ahead this year.
[5] refine, elliptical, op: tool_output_ref (descriptive) | thread 0 | USER: Who's even selling that tiny category at the bottom?
    SQL: SELECT DISTINCT rep FROM sales WHERE region = 'West' AND year = 2024 AND amount > 500 AND category = 'Appliances'
[6] new_thread | thread 1 | USER: Different question: who are the managers in the London office?
    SQL: SELECT name, salary FROM employees WHERE role = 'Manager' AND office = 'London'
[7] refine, elliptical | thread 1 | USER: Just the ones who joined in 2023 or later.
    SQL: SELECT name, salary FROM employees WHERE role = 'Manager' AND office = 'London' AND hire_date >= '2023-01-01'
[8] override, elliptical | thread 1 | USER: hmm, make it 2022 instead
    SQL: SELECT name, salary FROM employees WHERE role = 'Manager' AND office = 'London' AND hire_date >= '2022-01-01'
...
[15] return (restore turn 3), elliptical | thread 0 | USER: Back to those big West sales by category - apply that $$500 filter again and give me just the top one.
    SQL: SELECT category, SUM(amount) FROM sales WHERE region = 'West' AND year = 2024 AND amount > 500 GROUP BY category ORDER BY SUM(amount) DESC LIMIT 1
[16] refine, op: tool_output_ref (named) | thread 0 | USER: Office Supplies was in that breakdown too - who sells those?
    SQL: SELECT DISTINCT rep FROM sales WHERE region = 'West' AND year = 2024 AND amount > 500 AND category = 'Office Supplies'
[17] chitchat | USER: Thanks, that's what I needed for the Thursday review.
