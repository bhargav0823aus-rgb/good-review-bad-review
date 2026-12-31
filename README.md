# Good Review, Bad Review

Is this film review positive or negative? **Logistic regression** answers by giving every word a number: *wonderful* is +2.2, *dull* is −2.2. Add up the numbers in a review, and the total tells you which way it leans.

The interesting part is where the numbers come from. Nobody types them in. The program starts with all zeros and learns them, using gradients worked out by hand and no machine learning library.

![How it works](images/how-it-works.png)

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

### How big a step?

Too small and it takes forever. Too big and it jumps over the bottom of the valley and lands higher up the other side. There is a formula for the longest safe step, so there is no need to guess.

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

## Where it goes wrong

| Review | It says | Why |
|---|---|---|
| a good film | 97% positive ✓ | |
| not a good film | **72% positive** ✗ | *not* and *not a* (−2.4) cannot outweigh *good* and *film* (+2.8) |
| not bad at all | **3% positive** ✗ | *bad*, *not* and *at all* are each negative on their own |

It also gave almost 100% to a real review saying that a film is "anything but fun". It sees *fun* and has no idea that *anything but* turns it around.

That is the limit of adding up words. **Meaning depends on order**, and a sum has no order. Pairs help a little, but the next step is a model that reads words in sequence, which I build in [networks-with-memory](https://github.com/bhargav0823aus-rgb/networks-with-memory).

## Code map

![Every file and function](docs/code-map.png)

Each box is a file. Orange boxes are the ones you run, and arrows show which file uses which. **[Read the full guide](docs/CODE_MAP.md)** for what each of the 24 functions, classes and methods does, why it is there, and what uses it.

## Run it

```bash
pip install -e .[dev]
python -m pytest                # needs no data
python download.py              # 3 MB
python -m sentiment.evaluate    # about 2 minutes on a laptop CPU
python -m sentiment.plots
```

## Credits

- Socher et al., *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank* (2013), for the data, using the [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) version
