# Advanced QKV: How Attention Scores are Calculated

In the basic QKV tutorial, we saw how a single input vector is transformed into Query, Key, and Value vectors. Now, let's look at how these vectors interact in a sentence with multiple words (or tokens) to calculate "attention scores."

Attention scores determine how much focus one word should place on other words in the sentence when representing itself.

## The Process: A Step-by-Step Guide

Let's take the simple sentence: "The cat sat."

1.  **Embedding:** Each word is converted into a numerical vector called an "embedding."

2.  **QKV Creation:** For each word's embedding, we create a Query, a Key, and a Value vector through linear transformations.

3.  **Calculating Attention Scores:** This is the core of the process. To calculate the attention scores for a specific word (e.g., "cat"), we take its **Query** vector and compare it to the **Key** vectors of all other words in the sentence (including itself).

    The comparison is done using a mathematical operation called the **dot product**. A higher dot product score means the words are more "related" in the context of the current task.

    *   `score_cat_the` = dot_product(Query_cat, Key_the)
    *   `score_cat_cat` = dot_product(Query_cat, Key_cat)
    *   `score_cat_sat` = dot_product(Query_cat, Key_sat)

4.  **Softmax:** These raw scores are then passed through a **softmax** function, which converts them into a set of positive numbers that add up to 1. These are the final attention scores. They represent the percentage of attention the word "cat" should pay to each of the other words.

5.  **Weighted Sum of Values:** Finally, to get the final output representation for "cat," we take a weighted sum of the **Value** vectors of all the words, where the weights are the attention scores we just calculated.

    `output_cat` = (`attention_cat_the` * Value_the) + (`attention_cat_cat` * Value_cat) + (`attention_cat_sat` * Value_sat)

This process is repeated for every word in the sentence, allowing the model to build a rich, context-aware representation of each word.

## Visualization of Attention Scores

The following heatmap shows the attention scores for our example sentence. The y-axis represents the word that is "paying attention" (the Query), and the x-axis represents the words being "attended to" (the Keys). Darker squares indicate higher attention scores.

![Attention Score Heatmap](attention_scores.png)
