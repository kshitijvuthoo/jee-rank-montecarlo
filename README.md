# jee-rank-montecarlo

After my exams, I had my JEE Advanced marks and nothing to do but wait for results. So I tried to predict my rank.

The model said ~440. I got 402. Not bad ;)

## The idea

The marks vs rank curve looks pretty much the same every year. The paper difficulty just shifts it up or down and stretches it a bit.

So you give it two numbers: the marks of **AIR 1** and **AIR 100**. For AIR 100 I used what coaching institutes were saying at that time (somewhere between 270 and 275, so I took 272.5). The model then rescales the old years' curves so they pass through these two points (this also takes care of max marks being different in some years) and reads your rank off them.

There are two problems though:
- The anchors are just estimates, so they can be off by a few marks.
- Old years don't agree on the shape below AIR 100, so you don't know which year's curve to trust.

That's where Monte Carlo comes in. It runs thousands of times, and each time it moves the anchors a little, picks one of the past years that looks similar, and reads off a rank. You end up with a bunch of possible ranks, and that spread is the range.

I take the median of these ranks, not the mean. Losing a few marks costs you more ranks than gaining a few marks gets you, because more people are packed together lower down the list. So the bad runs pull the mean up but the median doesn't really move. For 240 marks in 2025 the mean says 468, the median says 433, and the actual rank was about 400.

ps I only did it till AIR 500 as that would have been the worst case for me ;)

![raw vs normalised curves](figures/normalised_curves.png)

Left is the raw curves, right is after rescaling with the two anchors. They line up way better.

## Does it work? (backtesting)

One good guess for my own year doesn't prove much, so I tested it on all the years I have.

I took out one year, built the model from the other nine, predicted ranks for the year I took out, and compared them with what actually happened. Did this for all 10 years, checking ranks 201, 301, 401 and 501 each time, so 40 predictions.

For old years I don't have the coaching estimates, so I faked them by taking the real anchors and adding some random error. That way I could see how much a bad guess messes things up.

| How close the AIR 1 / AIR 100 guess is | Prediction off by | Real rank inside the 90% range | Range width |
|---|---|---|---|
| ~4 marks | ~11% | 100% | ~2x |
| ~7 marks | ~20% | 100% | ~3x |
| ~11 marks | ~34% | 100% | ~5x |
| no idea | ~87% | 92% | ~60x (useless) |

Range width = top of the range / bottom of the range (2x is something like 300 to 600).

![backtest](figures/backtest.png)

Bars are the 90% ranges, dots are the predictions and crosses are the real ranks (green if inside the range, red if not). This is with the ~7 marks guess.

What I learnt:
- The shape of the curve isn't the hard part, guessing the toppers' marks is.
- 2017 had crazy high scores, but after rescaling its curve looks pretty normal.
- Faking the guesses isn't ideal. A proper test should use the coaching predictions that actually came out each year, which is what I did for 2025 below.

## The 2025 test

2025 wasn't in the data the model learnt from, so it's a fair test. I only gave it what I actually had before results: AIR 100 somewhere around 270 to 275, so 272.5.

| 2025 marks | Actual rank | Model says (90% range) |
|---|---|---|
| 262 | 201 | 174 (92–311) |
| 240 | ~400 | 433 (258–796) |
| 234 | 501 | 539 (317–1032) |

On average the prediction was about 10% off, and all three real ranks were inside the 90% range. (The mean would have been about 15% off.)

The real AIR 100 ended up being 278, even higher than what coaching said, so the model is only as good as the anchors you give it. With the real anchors it actually goes a bit too far the other way near 500, because the 2025 curve was steeper than any year before it. (I guess the year I was predicting was an outlier itself.)

## Try it

```
pip install pandas numpy matplotlib
python predict_2025.py
```

```
Enter your JEE Advanced 2025 marks (out of 360): 250
Predicted rank: 295  (90% confidence: 174 - 515)
```

The AIR 1 / AIR 100 values are at the top of `predict_2025.py`, so you can change them and use it for other years.

The notebooks go through everything step by step, from looking at the data to the backtest.

## Data

Marks at every 100th rank from the official JEE (Advanced) reports for 2014 and 2016–2024 ([jeeadv.ac.in/reports.html](https://jeeadv.ac.in/reports.html)). 2015 is missing because its report only has a graph, not the table.
