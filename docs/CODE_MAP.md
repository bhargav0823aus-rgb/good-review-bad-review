# Code map: Good Review, Bad Review

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [features.py](../src/sentiment/features.py) | Turns each review into a row of ones and zeros. | nothing else here |
| [model.py](../src/sentiment/model.py) | Logistic regression, and Naive Bayes for comparison. | nothing else here |
| [groups.py](../src/sentiment/groups.py) | Works out which training snippets were cut from the same sentence. | nothing else here |
| [evaluate.py](../src/sentiment/evaluate.py) | Chooses the settings and scores every model. | [features.py](#featurespy), [groups.py](#groupspy), [model.py](#modelpy) |
| [plots.py](../src/sentiment/plots.py) | Draws the three pictures. | [evaluate.py](#evaluatepy), [features.py](#featurespy), [model.py](#modelpy) |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## features.py

Turns each review into a row of ones and zeros.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`pieces()`](../src/sentiment/features.py#L8) | Lists the words and word pairs in a review | A pair such as "not good" can then have its own number | `Features.fit`, `Features.transform` |
| [`class Features`](../src/sentiment/features.py#L16) | Remembers which pieces exist and gives each one a column | Training and test reviews must use the same columns | `downhill` in plots.py, `main` in evaluate.py, `try_settings` in evaluate.py |
| [`.__init__()`](../src/sentiment/features.py#L17) | Sets whether to use pairs and how rare a piece may be | Lets the experiment compare both versions | runs when you create one |
| [`.fit()`](../src/sentiment/features.py#L20) | Decides which pieces get a column | Pieces seen only once teach nothing | `main` in evaluate.py, `try_settings` in evaluate.py, `downhill` in plots.py |
| [`.transform()`](../src/sentiment/features.py#L26) | Turns reviews into a sparse table | Most cells are zero, so only the ones are stored | `main` in evaluate.py, `try_settings` in evaluate.py, `downhill` in plots.py |

## model.py

Logistic regression, and Naive Bayes for comparison.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`sigmoid()`](../src/sentiment/model.py#L9) | Squashes any number into the range 0 to 1 | Turns a total into a chance | `LogisticRegression.probability`, `loss_and_gradient` |
| [`loss_and_gradient()`](../src/sentiment/model.py#L14) | Measures how wrong the model is and which way is downhill | The heart of learning, worked out by hand | `LogisticRegression.fit`, `downhill` in plots.py |
| [`largest_safe_step()`](../src/sentiment/model.py#L26) | Works out the longest step that cannot overshoot | Saves guessing the learning rate | `LogisticRegression.fit` |
| [`class LogisticRegression`](../src/sentiment/model.py#L39) | Learns one number for every piece | The main model of this project | `downhill` in plots.py, `main` in evaluate.py, `try_settings` in evaluate.py |
| [`.__init__()`](../src/sentiment/model.py#L40) | Sets the number of steps, the pull towards zero, and momentum | These are the settings you can change | runs when you create one |
| [`.fit()`](../src/sentiment/model.py#L43) | Walks downhill, step by step | This is where the numbers are learned | `main` in evaluate.py, `try_settings` in evaluate.py, `downhill` in plots.py |
| [`.probability()`](../src/sentiment/model.py#L61) | Gives the chance that each review is positive | Useful when you want to know how sure it is | `.predict()`, `main` in evaluate.py |
| [`.predict()`](../src/sentiment/model.py#L64) | Says "positive" when the chance is above one half | Accuracy is measured on these yes or no answers | `main` in evaluate.py, `try_settings` in evaluate.py |
| [`class NaiveBayes`](../src/sentiment/model.py#L68) | The same kind of model, with numbers from counting | Shows how much the learning adds | `main` in evaluate.py |
| [`.fit()`](../src/sentiment/model.py#L71) | Works out each number from word counts | No steps are needed, so it is instant | `main` in evaluate.py |
| [`.predict()`](../src/sentiment/model.py#L78) | Adds up the numbers of the words, and says "positive" when the total is above zero | Gives answers that can be compared directly with logistic regression | `main` in evaluate.py |

## groups.py

Works out which training snippets were cut from the same sentence.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`group_by_sentence()`](../src/sentiment/groups.py#L10) | Gives every snippet a group number, shared by all snippets of one sentence | Pieces of one sentence must not land in both training and checking, or the check is far too easy | `main` in evaluate.py |

## evaluate.py

Chooses the settings and scores every model.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load()`](../src/sentiment/evaluate.py#L18) | Reads the reviews and their labels | Used by both the experiment and the pictures | `downhill` in plots.py, `main` |
| [`interval()`](../src/sentiment/evaluate.py#L23) | Re-draws the test reviews many times to see how much a score could vary | Shows which gaps are too small to trust | `main` |
| [`try_settings()`](../src/sentiment/evaluate.py#L29) | Scores several settings on a held-back part | Run twice, to compare a careful check with a careless one | `main` |
| [`main()`](../src/sentiment/evaluate.py#L36) | Runs the whole experiment and saves the results | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the three pictures.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`downhill()`](../src/sentiment/plots.py#L19) | Draws learning as a walk downhill, for two words and for the full model | Makes gradient descent visible | `main` |
| [`main()`](../src/sentiment/plots.py#L48) | Draws the strongest words, the careless check and the learning curve | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L13) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_sentiment.py](../tests/test_sentiment.py)**

- Sigmoid
- Gradient matches small nudges
- Loss goes down every step without momentum
- Matches scikit learn
- Naive bayes matches scikit learn
- Features
- Snippets of one sentence share a group
