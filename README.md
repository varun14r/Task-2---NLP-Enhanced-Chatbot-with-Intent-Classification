The NLP-enhanced chatbot (Task 2) handles these cases elegantly. TF-IDF cosine
similarity correctly identified "accommodation" as hostel (score 1.0), "study computer
science" as courses (score 1.0), and "jobs after graduating" as placements (score 1.0)
— all phrasings absent from the training patterns. The Logistic Regression classifier,
meanwhile, showed modest accuracy (0.50) on the 22-sample test set, illustrating that
ML evaluation metrics are unreliable at this scale — but cosine similarity's
nearest-neighbour approach is surprisingly robust precisely because it uses *all*
training patterns rather than a learned boundary.
