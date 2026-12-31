# Sentiment Analysis Using Logistic Regression

Is this film review positive or negative? **Logistic regression** answers by giving every word a number: *wonderful* is +2.2, *dull* is −2.2. Add up the numbers in a review, and the total tells you which way it leans.

The interesting part is where the numbers come from. Nobody types them in. The program starts with all zeros and learns them, using gradients worked out by hand and no machine learning library.

![How it works](images/how-it-works.png)

## Where this is used

Logistic regression is one of the most common methods there is. Banks use it to judge loans, doctors use it to estimate risks, and websites use it to guess whether you will click on something. It is popular because it is quick, and because you can read the numbers and see what the decision was based on.

It is also hidden inside almost every neural network that sorts things into groups. Their last layer does exactly this: multiply by numbers, add up, squash. So this project is a neural network of the smallest possible size, with one layer and one output. If you understand how it learns, you understand the core of the larger ones.

### From a total to a chance

![The S-curve and the penalty for wrong answers](images/s-curve.png)

**Left:** adding up the numbers of a review gives any value, for example +3.3 or −7. The S-curve turns that into a chance between 0 and 1. A total of 0 means "no idea", or 50%. A total of 2 gives 88%, and 4 gives 98%.

**Right:** to learn, the model needs to know how bad an answer is. The penalty, called the **loss**, looks only at the chance it gave to the right answer. 90% costs 0.11, 50% costs 0.69, and 1% costs 4.6. Being sure and wrong is by far the most expensive.

### The words used on this page

| Term | Meaning |
|---|---|
| Weight | the number that belongs to one word |
| Loss | how wrong the model is, averaged over all examples |
| Gradient | the slope: which way to move each weight so that the loss gets smaller |
| Held back | examples that the model does not learn from, so that they can be used to check it |

## Learning is a walk downhill

Picture a landscape where the height is how wrong the answers are. Learning means walking downhill until you reach the lowest point.

![Walking downhill](images/downhill.png)

On the left is a real, tiny version with only two words, *good* and *bad*. It starts at zero for both. Each dot is one step. After 60 steps it has worked out that *good* is worth about +1.5 and *bad* about −2.1.

On the right is the full model, with 79,225 numbers. Plain steps are slow. **Momentum** keeps some speed from the last step, like a ball rolling downhill, and gets there much sooner.

## How the code works

### Which way is down?

[model.py](src/sentiment/model.py) works out the slope for every number at once:

```python
z = X @ w + b
error = sigmoid(z) - y
return loss, X.T @ error / len(y) + shrink * w, error.mean()
```

`error` is simply **guess minus truth**. If the model says 0.9 and the answer is 0, the error is 0.9, and every word in that review gets pushed down. If the guess is right, nobody is pushed.

**The first step, by hand.** Suppose there are only four reviews: *good*, *good*, *bad*, and one that says both *good* and *bad*. The first two are positive and the last two are negative.

1. All weights start at 0, so every guess is 0.5.
2. The errors (guess minus truth) are −0.5, −0.5, +0.5 and +0.5.
3. *Good* is in reviews 1, 2 and 4, so its slope is (−0.5 − 0.5 + 0.5) / 4 = **−0.125**. *Bad* is in reviews 3 and 4, so its slope is (0.5 + 0.5) / 4 = **+0.25**.
4. Move against the slope: *good* becomes +0.125 and *bad* becomes −0.25.

After one step, both weights already point the right way. The rest is repetition:

| Steps | *good* | *bad* | Guess for "good" | Guess for "good" and "bad" |
|---|---|---|---|---|
| 0 | 0 | 0 | 50% | 50% |
| 1 | +0.12 | −0.25 | 53% | 47% |
| 10 | +0.89 | −1.77 | 73% | 32% |
| 100 | +2.27 | −5.63 | 95% | 7% |

*Bad* gets the larger weight, because it is never found in a positive review, while *good* is once found in a negative one. Nobody told the model that. It follows from the errors.

### How big a step?

Too small and it takes forever. Too big and it jumps over the bottom of the valley and lands higher up the other side. There is a formula for the longest safe step, so there is no need to guess.

### Why the weights are held back

In the small example, the weights would keep growing forever, because a bigger number always makes the model a little more certain. With 79,225 weights that is dangerous. The model could learn every training review by heart, including its accidents.

So each step also pulls all weights a little towards zero. In the code, this is the part `+ shrink * w`. How strong should the pull be? I tried six values on sentences that were held back. A very strong one gave 73.5%, and the best one (0.00003) gave 81.5%.

### Words and word pairs

[features.py](src/sentiment/features.py) gives a number to pairs as well as single words, so the model can learn that *not good* is different from *good*.

![Strongest words](results/words.png)

*Not too* at the top looks like a mistake, but it makes sense. *Not* (−1.7) and *too* (−2.2) are both negative alone. The pair's +2.6 is there to undo most of that, because "not too long" is not a complaint.

## The trap in this data

This was the most useful thing I learned here.

SST-2 has 67,349 training examples, but they are not separate reviews. Each sentence is cut into many overlapping snippets. *"a gorgeous , witty film"* gives *"gorgeous , witty film"*, *"witty film"* and so on.

The usual way to check a model is to hold back a random 10%. Here, that puts pieces of the **same sentence** in both the training part and the check. The model has already seen the answers.

So I also did it the careful way: [groups.py](src/sentiment/groups.py) works out which snippets come from the same sentence, and keeps them together.

![Results](results/scores.png)

| How the same model was checked | Accuracy |
|---|---|
| Careless: random snippets held back | **92.3%** |
| Careful: whole sentences held back | 81.5% |
| The real test, on new sentences | **81.4%** |

The careless check is wrong by 11 points. The careful one is almost exactly right.

## Results

Tested on 872 new sentences from SST-2.

| Method | Accuracy | 95% interval |
|---|---|---|
| Always say "positive" | 50.9% | |
| Naive Bayes, words | 80.2% | 77.5 to 82.7 |
| Naive Bayes, words and pairs | 80.3% | 77.6 to 82.7 |
| Logistic regression, words | 81.0% | 78.3 to 83.5 |
| **Logistic regression, words and pairs** | **81.4%** | 79.0 to 84.1 |

- **I cannot say which of the four is best.** The intervals overlap almost completely. With 872 sentences, a gap of one point means very little.
- **More data stops helping.** Going from 30,000 snippets to 67,349 adds less than one point. The limit is the method, not the amount of data.
- A test checks that the learned numbers match scikit-learn's.

### How much data does it need?

| Training snippets | 100 | 1,000 | 10,000 | 67,349 |
|---|---|---|---|---|
| Logistic regression | 54.5% | 67.7% | 77.9% | 81.4% |
| Naive Bayes | 55.7% | 65.5% | 78.1% | 80.3% |

With 100 examples, both are hardly better than guessing. Each step to ten times the data brings about 10 points at first, and then less and less. (Below the full amount, each number is the average of five random picks.)

## Where it goes wrong

| Review | It says | Why |
|---|---|---|
| a good film | 97% positive ✓ | |
| not a good film | **72% positive** ✗ | *not* and *not a* (−2.4) cannot outweigh *good* and *film* (+2.8) |
| not bad at all | **3% positive** ✗ | *bad*, *not* and *at all* are each negative on their own |

It also gave almost 100% to a real review saying that a film is "anything but fun". It sees *fun* and has no idea that *anything but* turns it around.

That is the limit of adding up words. **Meaning depends on order**, and a sum has no order. Pairs help a little, but the next step is a model that reads words in sequence, which I build in [rnn-gru-and-lstm-from-scratch](https://github.com/bhargav0823aus-rgb/rnn-gru-and-lstm-from-scratch).

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 24 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                # needs no data
python download.py              # 3 MB
python -m sentiment.evaluate    # about 2 minutes on a laptop CPU
python -m sentiment.plots
```

## Questions you might ask

**How is this different from Naive Bayes?** Both add up one number per word. Naive Bayes works out each number on its own, by counting. Logistic regression adjusts all of them together. If two words always appear side by side, they share the credit and are not counted twice.

**Why is it called regression, if it sorts things into two groups?** The name comes from what it does first. It fits a smooth curve that gives a chance. The decision comes afterwards, when you say that everything above one half is positive.

**What is momentum, exactly?** Each step uses part of the previous one. If the slope keeps pointing the same way, the steps grow. If it changes direction, they cancel out. The code does this in one line, with `carry * (new_w - w)`.

**What would come next?** A model that reads the words in order. As long as a review is only a pile of words, *not good* and *good, not...* will look too much alike.

## Credits

- Socher et al., *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank* (2013), for the data, using the [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) version
