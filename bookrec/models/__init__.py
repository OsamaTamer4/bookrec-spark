"""The four recommendation models.

Every model writes the same two tables, so the evaluation treats them equally:
  recs/<model>   user_id, book_id, rank      top-10 list for each evaluation user
  preds/<model>  user_id, book_id, rating, prediction      for the whole test set
"""
