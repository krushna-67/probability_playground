"""Undergraduate-level 8-part Teach Mode content for every major StatsLab concept."""

from __future__ import annotations

from utils.teach_mode import PracticeQuestion, TeachConcept

TEACH_CONCEPTS: dict[str, TeachConcept] = {
    "relative_frequency": TeachConcept(
        key="relative_frequency",
        title="Experimental vs. Theoretical Probability",
        theoretical_explanation=(
            "Theoretical probability uses the mathematical structure of an experiment—such as symmetry in a fair coin "
            "or fair die—to assign exact probabilities before any trials occur. Experimental (empirical) probability "
            "measures the relative frequency of an event in actual repeated trials. For small sample sizes, random "
            "fluctuations can pull the experimental proportion noticeably away from the theoretical value; as the number "
            "of independent trials grows, the relative frequency stabilizes near the true probability."
        ),
        formula_latex=r"\hat{p}_n(A) = \frac{k_n}{n}, \qquad P_{\text{fair}}(A) = \frac{|A|}{|\Omega|}",
        variables_explanation=[
            (r"$\hat{p}_n(A)$", "Experimental (empirical) probability of event $A$ after $n$ trials."),
            (r"$k_n$", "Observed count of trials in which event $A$ occurred."),
            (r"$n$", "Total number of independent, identical trials."),
            (r"$|A|$", "Number of equally likely outcomes favorable to $A$."),
            (r"$|\Omega|$", "Total number of outcomes in the finite sample space $\\Omega$."),
        ],
        worked_example=(
            "Suppose a fair 6-sided die is rolled $n = 60$ times and the face `4` appears $k = 13$ times. "
            "The experimental probability is $\\hat{p}_{60}(4) = 13/60 \\approx 0.2167$, whereas the theoretical "
            "probability is $P(4) = 1/6 \\approx 0.1667$. The discrepancy of $0.050$ is expected sampling noise "
            "for $n = 60$; rolling $n = 60{,}000$ times will typically reduce that error below $0.005$."
        ),
        interactive_experiment=(
            "In the Coin Toss tab above, first set **Number of Tosses = 20** and click **Run Coin Simulation** "
            "several times with different seeds. Observe how wildly $\\hat{p}$ swings (often $0.35$ to $0.65$). "
            "Then increase **Number of Tosses = 50,000** and watch the blue convergence curve settle tightly around $0.5$."
        ),
        common_mistakes=[
            "Gambler's Fallacy: believing that 5 heads in a row makes tails 'due' on the 6th toss. Independent coins have no memory; $P(\\text{Tails})$ remains $0.5$.",
            "Expecting exact counts in small samples (e.g., expecting *exactly* 5 heads in 10 tosses). Randomness guarantees long-run *proportion* convergence, not exact short-run counts.",
            "Applying $|A|/|\\Omega|$ when outcomes are not equally likely (such as a biased coin).",
        ],
        practice_questions=[
            PracticeQuestion(
                prompt="A fair coin is tossed 4 times and lands on Heads all 4 times. What is the probability of Heads on the 5th toss?",
                options=["1/16", "1/5", "1/2", "15/16"],
                correct_index=2,
                explanation="Tosses of a fair coin are independent, so prior outcomes do not change the 5th toss: $P(H_5) = 1/2$.",
            ),
            PracticeQuestion(
                prompt="In 250 rolls of a die, an even number occurs 120 times. What is the experimental probability of rolling an even number?",
                options=["0.48", "0.50", "0.52", "0.40"],
                correct_index=0,
                explanation="The experimental probability is $120 / 250 = 0.48$.",
            ),
            PracticeQuestion(
                prompt="As the number of independent coin tosses $n$ increases from 100 to 100,000, what happens to $|\\text{Heads} - 0.5n|$ versus $|\\text{Heads}/n - 0.5|$?",
                options=[
                    "Both always shrink to 0.",
                    "The count difference $|\\text{Heads} - 0.5n|$ tends to grow (like $\\sqrt{n}$), while the proportion difference $|\\text{Heads}/n - 0.5|$ shrinks toward 0.",
                    "The proportion difference grows while the count difference stays constant.",
                    "Neither changes with $n$.",
                ],
                correct_index=1,
                explanation="The standard deviation of the *count* grows as $\\sqrt{np(1-p)} \\propto \\sqrt{n}$, while the standard deviation of the *proportion* shrinks as $\\sqrt{p(1-p)/n} \\propto 1/\\sqrt{n}$.",
            ),
        ],
    ),
    "conditional_probability": TeachConcept(
        key="conditional_probability",
        title="Conditional Probability & Independence",
        theoretical_explanation=(
            "Conditional probability $P(A \\mid B)$ measures the probability that event $A$ occurs given that we already "
            "know event $B$ has occurred. Conditioning restricts our sample space from $\\Omega$ down to $B$, so we divide "
            "the overlap $P(A \\cap B)$ by the total probability of the new sample space $P(B)$. Two events $A$ and $B$ "
            "are independent if learning that $B$ occurred gives zero new information about $A$, meaning $P(A \\mid B) = P(A)$."
        ),
        formula_latex=r"P(A \mid B) = \frac{P(A \cap B)}{P(B)} \quad (P(B) > 0), \qquad A \perp B \iff P(A \cap B) = P(A)P(B)",
        variables_explanation=[
            (r"$P(A \mid B)$", "Probability of event $A$ given that event $B$ occurred."),
            (r"$P(A \cap B)$", "Joint probability that both $A$ and $B$ occur together."),
            (r"$P(B)$", "Prior (marginal) probability of the conditioning event $B$, required to be $> 0$."),
            (r"$P(A)$", "Unconditional (prior) probability of $A$ before observing $B$."),
        ],
        worked_example=(
            "Suppose a standard 52-card deck is shuffled. Let $A$ = 'card is a Queen' ($P(A) = 4/52 = 1/13$) and "
            "$B$ = 'card is a Face Card (J, Q, K)' ($P(B) = 12/52 = 3/13$). Because every Queen is a face card, "
            "$P(A \\cap B) = P(A) = 4/52$. Therefore, $P(A \\mid B) = (4/52)/(12/52) = 4/12 = 1/3$. Since "
            "$1/3 \\neq 1/13$, $A$ and $B$ are strongly dependent."
        ),
        interactive_experiment=(
            "Open the **Conditional Probability** tab. Set $P(A) = 0.30$ and $P(B) = 0.40$. First set $P(A \\cap B) = 0.12$ "
            "($= 0.30 \\times 0.40$) and verify that $P(A \\mid B) = 0.30 = P(A)$ (independent). Then raise $P(A \\cap B)$ "
            "to $0.25$ and observe how $P(A \\mid B)$ jumps to $0.625$."
        ),
        common_mistakes=[
            "Confusing $P(A \\mid B)$ with $P(B \\mid A)$ (prosecutor's fallacy). For example, $P(\\text{Wet Grass} \\mid \\text{Rain})$ is very high, while $P(\\text{Rain} \\mid \\text{Wet Grass})$ could be lower if sprinklers exist.",
            "Confusing **mutually exclusive** ($P(A \\cap B) = 0$) with **independent** ($P(A \\cap B) = P(A)P(B)$). If $P(A) > 0$ and $P(B) > 0$, mutually exclusive events are actually *maximally dependent*: knowing $B$ occurred forces $P(A \\mid B) = 0 \\neq P(A)$.",
            "Choosing $P(A \\cap B) > \\min(P(A), P(B))$, which violates basic probability axioms.",
        ],
        practice_questions=[
            PracticeQuestion(
                prompt="If $P(A) = 0.5$, $P(B) = 0.4$, and $A$ and $B$ are independent, what is $P(A \\mid B)$?",
                options=["0.20", "0.40", "0.50", "0.80"],
                correct_index=2,
                explanation="By definition of independence, knowing $B$ occurred does not alter the probability of $A$: $P(A \\mid B) = P(A) = 0.50$.",
            ),
            PracticeQuestion(
                prompt="Given $P(B) = 0.6$ and $P(A \\cap B) = 0.15$, what is $P(A \\mid B)$?",
                options=["0.09", "0.25", "0.45", "0.75"],
                correct_index=1,
                explanation="$P(A \\mid B) = P(A \\cap B) / P(B) = 0.15 / 0.60 = 0.25$.",
            ),
            PracticeQuestion(
                prompt="Events $A$ and $B$ have $P(A) = 0.3$ and $P(B) = 0.4$, and are mutually exclusive. Are they independent?",
                options=[
                    "Yes, because they do not overlap.",
                    "No, because $P(A \\cap B) = 0 \\neq 0.3 \\times 0.4 = 0.12$.",
                    "Only if $P(A \\cup B) = 1$.",
                    "Cannot be determined without $P(A \\mid B)$.",
                ],
                correct_index=1,
                explanation="Mutual exclusivity means $P(A \\cap B) = 0$, whereas independence requires $P(A \\cap B) = P(A)P(B) = 0.12 \\neq 0$.",
            ),
        ],
    ),
    "bayes_theorem": TeachConcept(
        key="bayes_theorem",
        title="Bayes' Theorem",
        theoretical_explanation=(
            "Bayes' Theorem tells us how to update our prior belief in a hypothesis $H$ after observing new evidence $E$. "
            "Rather than jumping directly from $P(E \\mid H)$ (how likely the evidence is if the hypothesis is true) to "
            "$P(H \\mid E)$ (how likely the hypothesis is given the evidence), Bayes' rule weights the true-positive likelihood "
            "by the prior prevalence $P(H)$ and divides by the total probability of seeing the evidence $P(E)$ across all scenarios."
        ),
        formula_latex=r"P(H \mid E) = \frac{P(E \mid H)\,P(H)}{P(E \mid H)\,P(H) + P(E \mid \neg H)\,P(\neg H)}",
        variables_explanation=[
            (r"$P(H)$", "Prior probability of the hypothesis (e.g., disease prevalence before testing)."),
            (r"$P(E \mid H)$", "Sensitivity / true positive rate: probability of observing evidence $E$ when $H$ is true."),
            (r"$P(E \mid \neg H)$", "False positive rate ($1 - \\text{specificity}$): probability of observing $E$ when $H$ is false."),
            (r"$P(H \mid E)$", "Posterior probability: updated probability that $H$ is true given evidence $E$."),
        ],
        worked_example=(
            "Suppose a rare condition affects $1\\%$ of a population ($P(D) = 0.01$). A screening test has $95\\%$ sensitivity "
            "($P(+ \\mid D) = 0.95$) and a $5\\%$ false positive rate ($P(+ \\mid \\neg D) = 0.05$). Out of 1,000 people: "
            "10 have the condition (9.5 test positive), and 990 do not ($990 \\times 0.05 = 49.5$ test positive falsely). "
            "Total positives $= 9.5 + 49.5 = 59.0$, so $P(D \\mid +) = 9.5 / 59.0 \\approx 16.1\\%$—much lower than $95\\%$!"
        ),
        interactive_experiment=(
            "In the **Bayes' Theorem** tab, keep sensitivity at $0.95$ and false positive rate at $0.05$, then slide "
            "**Prior Probability $P(D)$** from $0.01$ up to $0.20$. Watch how the natural-frequency bar chart shifts "
            "from being dominated by False Positives to True Positives, raising the posterior from $16.1\\%$ to $82.6\\%$."
        ),
        common_mistakes=[
            "Base-Rate Neglect: ignoring a small prior $P(H)$ and assuming $P(H \\mid E) \\approx P(E \\mid H)$.",
            "Confusing specificity $P(- \\mid \\neg H)$ with false positive rate $P(+ \\mid \\neg H) = 1 - \\text{specificity}$.",
            "Forgetting the second term $P(E \\mid \\neg H)P(\\neg H)$ in the denominator $P(E)$.",
        ],
        practice_questions=[
            PracticeQuestion(
                prompt="A test has sensitivity 90% and false positive rate 10%, and disease prevalence is 2%. Which term equals $P(E)$ (total probability of a positive test)?",
                options=[
                    "0.90 × 0.02",
                    "0.90 × 0.02 + 0.10 × 0.98",
                    "0.90 × 0.98 + 0.10 × 0.02",
                    "0.90 + 0.10",
                ],
                correct_index=1,
                explanation="By the Law of Total Probability, $P(+) = P(+ \\mid D)P(D) + P(+ \\mid \\neg D)P(\\neg D) = 0.90(0.02) + 0.10(0.98) = 0.116$.",
            ),
            PracticeQuestion(
                prompt="Using the numbers from the previous question ($P(D)=0.02$, sensitivity $=0.90$, FPR $=0.10$), what is $P(D \\mid +)$?",
                options=["0.900", "0.500", "0.155", "0.020"],
                correct_index=2,
                explanation="$P(D \\mid +) = (0.90 \\times 0.02) / (0.90 \\times 0.02 + 0.10 \\times 0.98) = 0.018 / 0.116 \\approx 0.1552$ (15.5%).",
            ),
            PracticeQuestion(
                prompt="If a test has 0% false positives ($P(+ \\mid \\neg D) = 0$) and positive sensitivity, what is $P(D \\mid +)$ for any prior $P(D) > 0$?",
                options=["Depends on $P(D)$", "Equal to sensitivity", "1.0 (100%)", "0.0"],
                correct_index=2,
                explanation="If $P(+ \\mid \\neg D) = 0$, there are zero false positives, so every positive test comes from a true case: $P(D \\mid +) = 1.0$.",
            ),
        ],
    ),
    "law_of_large_numbers": TeachConcept(
        key="law_of_large_numbers",
        title="Law of Large Numbers (LLN)",
        theoretical_explanation=(
            "The Law of Large Numbers states that if we draw independent, identically distributed (i.i.d.) random "
            "observations $X_1, X_2, \\dots, X_n$ from a distribution with finite expected value $\\mu = E[X]$, then as $n$ "
            "increases, the sample mean $\\bar{X}_n$ converges to $\\mu$. Intuitively, extreme highs and lows cancel out over "
            "many independent repetitions, and the variance of the sample mean $\\text{Var}(\\bar{X}_n) = \\sigma^2 / n$ shrinks to zero."
        ),
        formula_latex=r"\bar{X}_n = \frac{1}{n}\sum_{i=1}^{n} X_i \xrightarrow{n \to \infty} \mu = E[X], \qquad \text{Var}(\bar{X}_n) = \frac{\sigma^2}{n}",
        variables_explanation=[
            (r"$X_i$", "The $i$-th i.i.d. random variable with mean $\\mu$ and finite variance $\\sigma^2$."),
            (r"$\bar{X}_n$", "Running sample average after $n$ observations."),
            (r"$\mu = E[X]$", "Theoretical expected value (population mean) of a single draw."),
            (r"$\sigma^2$", "Variance of a single observation."),
        ],
        worked_example=(
            "For a fair 6-sided die, each roll has expected value $\\mu = (1+2+3+4+5+6)/6 = 3.5$ and variance "
            "$\\sigma^2 = 35/12 \\approx 2.917$. After $n = 10$ rolls, the standard deviation of the sample average is "
            "$\\sqrt{2.917/10} \\approx 0.540$, so averages like $2.9$ or $4.1$ happen often. After $n = 10{,}000$ rolls, "
            "the standard deviation of $\\bar{X}_{10000}$ drops to $\\sqrt{2.917/10000} \\approx 0.017$, keeping $\\bar{X}$ tightly near $3.5$."
        ),
        interactive_experiment=(
            "Open the **Law of Large Numbers** tab, select **Fair 6-Sided Die**, set **Simultaneous Paths = 5**, and run "
            "$n = 20{,}000$ trials. Notice how all 5 independent trajectories fan out early ($n < 200$) and then funnel into "
            "a narrow band around the dashed red line $\\mu = 3.5$."
        ),
        common_mistakes=[
            "Confusing LLN with the Central Limit Theorem: LLN describes *where* the sample mean converges (a single point $\\mu$), whereas CLT describes the *shape* of fluctuations around $\\mu$ (a Normal distribution).",
            "Thinking LLN forces past deviations to be 'balanced out' by opposite future outcomes; convergence happens because past deviations get diluted by dividing by a larger $n$.",
            "Assuming LLN holds for distributions without a finite mean (such as the Cauchy distribution).",
        ],
        practice_questions=[
            PracticeQuestion(
                prompt="If $X_1, \\dots, X_n$ are i.i.d. with mean $\\mu = 10$ and variance $\\sigma^2 = 36$, what is $\\text{Var}(\\bar{X}_{100})$?",
                options=["36", "3.6", "0.36", "0.60"],
                correct_index=2,
                explanation="$\\text{Var}(\\bar{X}_n) = \\sigma^2 / n = 36 / 100 = 0.36$.",
            ),
            PracticeQuestion(
                prompt="Why does the sample average $\\bar{X}_n$ converge to $\\mu$ as $n \\to \\infty$?",
                options=[
                    "Because later draws are forced to compensate for earlier draws.",
                    "Because any fixed early error is divided by $n$ and the variance of $\\bar{X}_n$ shrinks at rate $1/n$.",
                    "Because individual observations $X_i$ become less random over time.",
                    "Because $E[X]$ changes to match $\\bar{X}_n$.",
                ],
                correct_index=1,
                explanation="Early fluctuations are diluted as $n$ grows, and $\\text{Var}(\\bar{X}_n) = \\sigma^2/n \\to 0$.",
            ),
            PracticeQuestion(
                prompt="To cut the standard deviation of the sample mean $\\bar{X}_n$ in half, by what factor must you multiply the sample size $n$?",
                options=["2", "4", "8", "16"],
                correct_index=1,
                explanation="Since $\\text{SD}(\\bar{X}_n) = \\sigma / \\sqrt{n}$, halving it requires multiplying $n$ by $2^2 = 4$.",
            ),
        ],
    ),
    "distributions": TeachConcept(
        key="distributions",
        title="Discrete & Continuous Probability Distributions",
        theoretical_explanation=(
            "A probability distribution specifies all possible values of a random variable and how probability is allocated "
            "across them. Discrete random variables (Bernoulli, Binomial, Poisson) take countable values and are described by "
            "a Probability Mass Function (PMF) $P(X = k)$. Continuous random variables (Normal, Uniform) take uncountable values "
            "over an interval and are described by a Probability Density Function (PDF) $f(x)$, where probabilities equal areas under $f(x)$."
        ),
        formula_latex=r"\text{Discrete: } \sum_{k} P(X = k) = 1, \qquad \text{Continuous: } P(a \le X \le b) = \int_a^b f(x)\,dx",
        variables_explanation=[
            (r"$P(X = k)$", "Probability mass at discrete outcome $k$."),
            (r"$f(x)$", "Probability density at $x$ (can exceed $1$ for narrow continuous distributions; area under curve $= 1$)."),
            (r"$E[X]$", "Expected value (center of mass / theoretical long-run average)."),
            (r"$\text{Var}(X)$", "Variance $E[(X - E[X])^2]$, measuring spread around the mean."),
        ],
        worked_example=(
            "For a **Binomial(n = 10, p = 0.3)** random variable (number of successes in 10 independent trials), "
            "$E[X] = np = 3.0$ and $\\text{Var}(X) = np(1 - p) = 10(0.3)(0.7) = 2.1$. The probability of getting "
            "exactly $k = 3$ successes is $P(X = 3) = \\binom{10}{3}(0.3)^3(0.7)^7 \\approx 0.2668$."
        ),
        interactive_experiment=(
            "Select **Binomial Distribution** on this page with $n = 20$ and drag $p$ from $0.1$ to $0.5$ to $0.9$. "
            "Notice how the distribution shifts from right-skewed ($p=0.1$) to symmetric ($p=0.5$) to left-skewed ($p=0.9$), "
            "and note that $\\text{Var}(X)$ peaks when $p = 0.5$."
        ),
        common_mistakes=[
            "Reading a continuous PDF height $f(x)$ as a probability. For any continuous random variable, $P(X = x) = 0$; only intervals have positive probability.",
            "Using the Binomial distribution when trials are drawn *without replacement* from a small population (which violates independence).",
            "Confusing Poisson rate $\\lambda$ (mean count per unit interval) with a probability—$\\lambda$ can be any positive number, including $> 1$.",
        ],
        practice_questions=[
            PracticeQuestion(
                prompt="For a continuous Normal random variable $X \\sim \\mathcal{N}(50, 10^2)$, what is $P(X = 50)$?",
                options=["0.50", "0.04", "0.0", "1.0"],
                correct_index=2,
                explanation="For any continuous distribution, the probability at a single exact point is $0$ because the interval width is $0$.",
            ),
            PracticeQuestion(
                prompt="If $X \\sim \\text{Poisson}(\\lambda = 4)$, what are $E[X]$ and $\\text{Var}(X)$?",
                options=[
                    "Mean = 4, Variance = 2",
                    "Mean = 4, Variance = 4",
                    "Mean = 2, Variance = 4",
                    "Mean = 4, Variance = 16",
                ],
                correct_index=1,
                explanation="A defining property of the Poisson($\\lambda$) distribution is that both its mean and variance equal $\\lambda = 4$.",
            ),
            PracticeQuestion(
                prompt="For $X \\sim \\text{Uniform}(2, 8)$, what is $E[X]$ and $\\text{Var}(X)$?",
                options=[
                    "E[X] = 5, Var(X) = 3",
                    "E[X] = 5, Var(X) = 6",
                    "E[X] = 4, Var(X) = 3",
                    "E[X] = 5, Var(X) = 12",
                ],
                correct_index=0,
                explanation="$E[X] = (2+8)/2 = 5$, and $\\text{Var}(X) = (8-2)^2 / 12 = 36 / 12 = 3$.",
            ),
        ],
    ),
    "central_limit_theorem": TeachConcept(
        key="central_limit_theorem",
        title="The Central Limit Theorem (CLT)",
        theoretical_explanation=(
            "The Central Limit Theorem explains why the Normal distribution appears everywhere in statistics. "
            "Regardless of whether the underlying population distribution is skewed, uniform, discrete, or bimodal, "
            "the sampling distribution of the sample mean $\\bar{X}_n$ approaches a Normal distribution with mean $\\mu$ "
            "and standard deviation (standard error) $\\sigma / \\sqrt{n}$ as the sample size $n$ becomes large (provided $\\sigma < \\infty$)."
        ),
        formula_latex=r"\bar{X}_n \overset{\text{approx}}{\sim} \mathcal{N}\!\left(\mu,\; \frac{\sigma^2}{n}\right), \qquad \text{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}",
        variables_explanation=[
            (r"$\bar{X}_n$", "Mean of a random sample of size $n$."),
            (r"$\mu$", "Population mean of the original distribution."),
            (r"$\sigma$", "Population standard deviation of a single observation."),
            (r"$n$", "Size of each individual sample (larger $n$ makes $\\bar{X}_n$ tighter and more Normal)."),
            (r"$\text{SE}(\bar{X}_n)$", "Standard error of the mean, measuring spread across repeated sample means."),
        ],
        worked_example=(
            "Suppose wait times follow a heavily right-skewed Exponential($\\lambda = 0.5$) distribution, which has "
            "$\\mu = 2$ minutes and $\\sigma = 2$ minutes. If we repeatedly sample $n = 64$ customers and compute each "
            "sample's mean wait time, the CLT guarantees $\\bar{X}_{64}$ is approximately Normal with mean $2.0$ and "
            "standard error $\\text{SE} = 2 / \\sqrt{64} = 0.25$ minutes—even though individual wait times are strongly skewed."
        ),
        interactive_experiment=(
            "Select **Exponential** or **Bimodal Mixture** as the population, set **Number of Samples = 2,000**, and test "
            "three sample sizes: $n = 2$, $n = 10$, and $n = 40$. Watch the green histogram transform from skewed/bimodal "
            "at $n = 2$ into an almost exact match with the navy Normal curve at $n = 40$."
        ),
        common_mistakes=[
            "Thinking the *individual observations* become Normal when $n$ is large. The population histogram stays skewed/bimodal; only the distribution of *sample means* becomes Normal.",
            "Confusing **Number of Samples ($k$)** with **Sample Size ($n$)**. Increasing $k$ gives a smoother histogram of sample means, while increasing $n$ makes the sampling distribution *narrower* and *more Normal*.",
            "Confusing population standard deviation $\\sigma$ with standard error $\\sigma / \\sqrt{n}$.",
        ],
        practice_questions=[
            PracticeQuestion(
                prompt="A strongly right-skewed population has $\\mu = 50$ and $\\sigma = 12$. For samples of size $n = 36$, what is the approximate distribution of $\\bar{X}$?",
                options=[
                    "Right-skewed with mean 50 and SD 12",
                    "Approximately Normal with mean 50 and SD 2",
                    "Approximately Normal with mean 50 and SD 12",
                    "Approximately Normal with mean 50/36 and SD 2",
                ],
                correct_index=1,
                explanation="By CLT, $\\bar{X} \\approx \\mathcal{N}(\\mu, (\\sigma/\\sqrt{n})^2) = \\mathcal{N}(50, (12/6)^2) = \\mathcal{N}(50, 2^2)$.",
            ),
            PracticeQuestion(
                prompt="In a CLT simulation, you keep $n = 5$ fixed and increase the number of simulated samples from 200 to 5,000. What happens?",
                options=[
                    "The standard error drops by a factor of 5.",
                    "The sampling distribution becomes much more Normal.",
                    "The histogram of sample means becomes smoother and less noisy, but keeps the same spread and skewness dictated by $n = 5$.",
                    "The population distribution becomes Normal.",
                ],
                correct_index=2,
                explanation="Normality and standard error $\\sigma/\\sqrt{n}$ depend on the *sample size* $n$, not the number of repeated samples $k$.",
            ),
            PracticeQuestion(
                prompt="Why is the CLT foundational for confidence intervals and t-tests?",
                options=[
                    "It proves all real-world datasets are Normal.",
                    "It allows us to compute probabilities and critical values for $\\bar{X}$ using Normal/t curves even when the underlying data are non-Normal.",
                    "It eliminates sampling error completely.",
                    "It guarantees the sample median equals the population mean.",
                ],
                correct_index=1,
                explanation="CLT justifies Normal-based inference on sample means without requiring the raw population to be Normal (for sufficiently large $n$).",
            ),
        ],
    ),
    "descriptive_stats": TeachConcept(
        key="descriptive_stats",
        title="Descriptive Statistics: Center & Spread",
        theoretical_explanation=(
            "Descriptive statistics summarize a dataset's center (mean, median, mode) and variability (range, variance, "
            "standard deviation, IQR). The mean and standard deviation use every observation and are sensitive to outliers, "
            "while the median and interquartile range (IQR = $Q_3 - Q_1$) are robust against extreme values."
        ),
        formula_latex=r"\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i, \qquad s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2, \qquad \text{IQR} = Q_3 - Q_1",
        variables_explanation=[
            (r"$\bar{x}$", "Sample arithmetic mean."),
            (r"$s^2, s$", "Sample variance and sample standard deviation (using Bessel's correction $n - 1$)."),
            (r"$Q_1, Q_3$", "25th and 75th percentiles (first and third quartiles)."),
            (r"$\text{IQR}$", "Interquartile range, covering the middle $50\\%$ of observations."),
        ],
        worked_example=(
            "For the dataset $[2, 4, 4, 6, 14]$: $\\bar{x} = 30/5 = 6$, median $= 4$, mode $= 4$ (appears twice), "
            "range $= 14 - 2 = 12$, and sample variance $s^2 = [(2-6)^2 + (4-6)^2 + (4-6)^2 + (6-6)^2 + (14-6)^2] / 4 = 88/4 = 22$, "
            "so $s = \\sqrt{22} \\approx 4.69$. Notice how the single outlier `14` pulls the mean ($6$) above the median ($4$)."
        ),
        interactive_experiment=(
            "In the **Descriptive Statistics & Data Lab** tab, examine the built-in dataset histograms and box plots. "
            "Compare the dashed red **Mean** line against the dotted teal **Median** line to spot right-skew or left-skew."
        ),
        common_mistakes=[
            "Dividing sample variance by $n$ instead of $n - 1$ when estimating population variance from a sample.",
            "Using the mean and standard deviation alone to describe heavily skewed data (such as household income) instead of reporting median and IQR.",
            "Confusing variance ($\\text{units}^2$) with standard deviation (same units as the data).",
        ],
        practice_questions=[
            PracticeQuestion(
                prompt="Why does sample variance divide by $n - 1$ instead of $n$?",
                options=[
                    "To make the variance smaller.",
                    "Because deviations around the sample mean $\\bar{x}$ underestimate deviations around the true $\\mu$, and dividing by $n-1$ makes $s^2$ an unbiased estimator of $\\sigma^2$.",
                    "Because one observation is always discarded.",
                    "Only for convenience in hand calculations.",
                ],
                correct_index=1,
                explanation="Using $\\bar{x}$ instead of $\\mu$ consumes 1 degree of freedom; Bessel's correction ($n-1$) makes $E[s^2] = \\sigma^2$.",
            ),
            PracticeQuestion(
                prompt="If you add a constant $+10$ to every value in a dataset, what happens to the mean and standard deviation?",
                options=[
                    "Both increase by 10.",
                    "Mean increases by 10; standard deviation stays unchanged.",
                    "Mean stays unchanged; standard deviation increases by 10.",
                    "Both are multiplied by 10.",
                ],
                correct_index=1,
                explanation="Shifting all points by $+10$ shifts the center by $+10$ without changing distances between points, so SD is unchanged.",
            ),
            PracticeQuestion(
                prompt="Which pair of statistics is most resistant to a single extreme outlier?",
                options=[
                    "Mean and Range",
                    "Mean and Standard Deviation",
                    "Median and IQR",
                    "Mode and Variance",
                ],
                correct_index=2,
                explanation="Both median and IQR depend on middle ranks rather than extreme magnitudes.",
            ),
        ],
    ),
    "correlation": TeachConcept(
        key="correlation",
        title="Correlation & Covariance",
        theoretical_explanation=(
            "Covariance measures the direction in which two quantitative variables move together, while Pearson's correlation "
            "coefficient $r$ standardizes covariance by dividing by both standard deviations. As a result, $r$ is dimensionless "
            "and always bounded in $[-1, +1]$: $+1$ indicates a perfect positive linear relationship, $-1$ indicates a perfect "
            "negative linear relationship, and $0$ indicates no *linear* association."
        ),
        formula_latex=r"\text{Cov}(X,Y) = \frac{1}{n-1}\sum_{i=1}^n (x_i-\bar{x})(y_i-\bar{y}), \qquad r = \frac{\text{Cov}(X,Y)}{s_X s_Y}",
        variables_explanation=[
            (r"$\text{Cov}(X,Y)$", "Sample covariance (depends on the measurement units of $X$ and $Y$)."),
            (r"$r$", "Pearson correlation coefficient in $[-1, 1]$, invariant to positive linear rescaling."),
            (r"$s_X, s_Y$", "Sample standard deviations of $X$ and $Y$."),
        ],
        worked_example=(
            "Suppose $\\text{Cov}(\\text{Study Hours}, \\text{Exam Score}) = 18.0$, $s_{\\text{Hours}} = 3.0$, and "
            "$s_{\\text{Score}} = 10.0$. Then $r = 18.0 / (3.0 \\times 10.0) = 0.60$, indicating a moderately strong "
            "positive linear relationship. If study time were converted from hours to minutes ($\\times 60$), covariance "
            "would multiply by $60$, while $r$ would remain $0.60$."
        ),
        interactive_experiment=(
            "Open the **Correlation & Covariance** tab and inspect the heatmap. Plot `study_hours_weekly` vs `final_exam_score` "
            "(positive correlation) and compare with `sleep_hours_avg` or another pair to observe weaker or near-zero relationships."
        ),
        common_mistakes=[
            "Concluding that correlation implies causation ($r = 0.85$ does not prove $X$ causes $Y$; confounding variables may drive both).",
            "Assuming $r = 0$ means *no relationship at all*. A U-shaped parabola $y = x^2$ symmetric around $0$ has $r = 0$ despite a deterministic nonlinear relationship!",
            "Over-interpreting covariance magnitude without normalizing by $s_X s_Y$.",
        ],
        practice_questions=[
            PracticeQuestion(
                prompt="If $r(X, Y) = -0.82$, what does this indicate?",
                options=[
                    "X causes Y to decrease.",
                    "A strong negative linear relationship: higher X tends to accompany lower Y.",
                    "Almost no relationship because the value is negative.",
                    "The calculation must be invalid since correlation cannot be negative.",
                ],
                correct_index=1,
                explanation="Negative values near $-1$ indicate a strong downward linear association.",
            ),
            PracticeQuestion(
                prompt="Every Y value is multiplied by 2 and every X value is converted from meters to centimeters (multiplied by 100). How does Pearson's $r$ change?",
                options=[
                    "Multiplies by 200",
                    "Multiplies by 2",
                    "Remains unchanged",
                    "Divides by 200",
                ],
                correct_index=2,
                explanation="Pearson correlation is scale-invariant under positive linear transformations.",
            ),
            PracticeQuestion(
                prompt="Can two variables have a strong deterministic relationship yet have Pearson correlation $r = 0$?",
                options=[
                    "No, deterministic relationships always have $|r| = 1$.",
                    "Yes, if the relationship is symmetric and nonlinear (e.g., $y = x^2$ on $[-2, 2]$).",
                    "Only when $n < 5$.",
                    "Only if both variables have zero variance.",
                ],
                correct_index=1,
                explanation="Pearson $r$ measures *linear* association only; symmetric curves like $y = x^2$ around $x=0$ give $r = 0$.",
            ),
        ],
    ),
    "inference": TeachConcept(
        key="inference",
        title="Confidence Intervals & Hypothesis Testing",
        theoretical_explanation=(
            "A confidence interval gives a plausible range of values for an unknown population parameter $\\mu$. When the "
            "population standard deviation $\\sigma$ is known, we use a $z$-interval; when $\\sigma$ is unknown and estimated "
            "by sample $s$, extra uncertainty requires Student's $t$-distribution ($\\text{df} = n - 1$). In a hypothesis test, "
            "we assume the null hypothesis $H_0$ is true and compute the $p$-value: the probability of observing a test "
            "statistic at least as extreme as ours *if $H_0$ were actually true*."
        ),
        formula_latex=r"\text{CI: } \bar{x} \pm t^*_{\alpha/2,\,n-1}\,\frac{s}{\sqrt{n}}, \qquad t = \frac{\bar{x} - \mu_0}{s/\sqrt{n}}",
        variables_explanation=[
            (r"$\bar{x}$", "Sample mean."),
            (r"$s / \sqrt{n}$", "Estimated standard error of the sample mean."),
            (r"$t^*_{\alpha/2,\,n-1}$", "Critical value from Student's $t$-distribution with $n - 1$ degrees of freedom."),
            (r"$\mu_0$", "Null-hypothesized population mean."),
            (r"$p\text{-value}$", "Probability, assuming $H_0$ is true, of obtaining a $t$-statistic as extreme as or more extreme than observed."),
        ],
        worked_example=(
            "A sample of $n = 25$ students has mean $\\bar{x} = 76$ and sample SD $s = 10$. To test $H_0: \\mu = 70$ vs "
            "$H_a: \\mu \\neq 70$ at $\\alpha = 0.05$: $\\text{SE} = 10 / \\sqrt{25} = 2$, $t = (76 - 70)/2 = 3.0$ with "
            "$\\text{df} = 24$. The two-sided $p$-value is $0.0062 < 0.05$, so we reject $H_0$. The $95\\%$ CI is "
            "$76 \\pm 2.064(2) = [71.87, 80.13]$, which excludes $70$."
        ),
        interactive_experiment=(
            "In the **Confidence Intervals** tab, toggle between **Known $\\sigma$ (z-interval)** and **Unknown $\\sigma$ (t-interval)** "
            "at small sample size $n = 8$. Notice the $t$-interval is noticeably wider due to heavier $t$-tails. Then test the worked "
            "example ($\\bar{x}=76, s=10, n=25, \\mu_0=70$) in the **Hypothesis Testing** tab."
        ),
        common_mistakes=[
            "**Misinterpreting the p-value**: $p = 0.03$ does NOT mean there is a $3\\%$ probability that $H_0$ is true! It means *if $H_0$ were true*, data this extreme would occur $3\\%$ of the time.",
            "**Misinterpreting a 95% CI**: A computed interval $[71.9, 80.1]$ does not mean '$\\mu$ moves around'; $\\mu$ is fixed, and $95\\%$ is the long-run capture rate of the interval-construction procedure.",
            "Using $z^*$ instead of $t^*$ when $\\sigma$ is unknown and $n$ is small.",
        ],
        practice_questions=[
            PracticeQuestion(
                prompt="A one-sample t-test yields $p = 0.02$. Which statement is statistically accurate?",
                options=[
                    "There is a 2% probability that the null hypothesis is true.",
                    "There is a 98% probability that the alternative hypothesis is true.",
                    "If the null hypothesis were true, a test statistic at least as extreme as observed would occur 2% of the time by chance.",
                    "The effect size must be huge.",
                ],
                correct_index=2,
                explanation="The $p$-value is conditioned on $H_0$ being true: $P(\\text{data this extreme or more} \\mid H_0)$.",
            ),
            PracticeQuestion(
                prompt="Holding sample mean, SD, and sample size fixed, how does a 99% confidence interval compare to a 90% confidence interval?",
                options=[
                    "The 99% CI is narrower.",
                    "The 99% CI is wider.",
                    "Both have the exact same width.",
                    "Only the center changes.",
                ],
                correct_index=1,
                explanation="Higher confidence requires a larger critical value ($t^*$ or $z^*$), widening the margin of error.",
            ),
            PracticeQuestion(
                prompt="When should you use a $t$-interval instead of a $z$-interval for a population mean?",
                options=[
                    "Whenever the population standard deviation $\\sigma$ is unknown and estimated by sample $s$.",
                    "Only when $n > 100$.",
                    "Only when the sample mean is negative.",
                    "Whenever $\\sigma$ is known exactly.",
                ],
                correct_index=0,
                explanation="Estimating $\\sigma$ with $s$ introduces additional variability modeled by the $t$-distribution with $\\text{df} = n - 1$.",
            ),
        ],
    ),
    "regression": TeachConcept(
        key="regression",
        title="Simple Linear Regression & Residuals",
        theoretical_explanation=(
            "Simple linear regression fits a straight line $\\hat{y} = \\hat{\\beta}_0 + \\hat{\\beta}_1 x$ that minimizes the "
            "Sum of Squared Errors (SSE), i.e., the sum of squared vertical residuals $e_i = y_i - \\hat{y}_i$. "
            "The coefficient of determination $R^2$ measures the fraction of total variance in $Y$ explained by the linear "
            "relationship with $X$. Inspecting residual plots checks key assumptions: linearity, constant variance (homoscedasticity), "
            "and absence of systematic curvature."
        ),
        formula_latex=r"\hat{\beta}_1 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = r\frac{s_y}{s_x}, \qquad \hat{\beta}_0 = \bar{y} - \hat{\beta}_1\bar{x}, \qquad R^2 = 1 - \frac{\text{SSE}}{\text{SST}}",
        variables_explanation=[
            (r"$\hat{\beta}_1$", "Estimated slope: predicted change in $Y$ per 1-unit increase in $X$."),
            (r"$\hat{\beta}_0$", "Estimated intercept: predicted $Y$ when $X = 0$."),
            (r"$e_i = y_i - \hat{y}_i$", "Residual (prediction error) for observation $i$."),
            (r"$R^2$", "Proportion of variation in $Y$ explained by the linear model ($0 \\le R^2 \\le 1$)."),
        ],
        worked_example=(
            "Suppose regressing `final_exam_score` ($Y$) on `study_hours_weekly` ($X$) yields $\\hat{y} = 42.0 + 3.2x$ "
            "with $R^2 = 0.72$. A student studying 1 more hour per week is predicted to score $3.2$ points higher on average, "
            "and $72\\%$ of exam score variance is linearly associated with study hours. If a student studies $10$ hours "
            "and scores $78$, the prediction is $\\hat{y} = 42.0 + 32.0 = 74.0$, giving residual $e = 78 - 74 = +4.0$."
        ),
        interactive_experiment=(
            "In the **Synthetic Generator** mode, keep slope at $2.5$ and raise **Noise SD** from $1.0$ to $12.0$. "
            "Observe how the fitted slope stays near $2.5$, while $R^2$ drops sharply and residuals spread out vertically."
        ),
        common_mistakes=[
            "**Extrapolation**: using the regression line far outside the observed range of $X$ where linearity may break down.",
            "Interpreting the intercept $\\hat{\\beta}_0$ literally when $X = 0$ is impossible or unobserved (e.g., height $= 0$).",
            "Relying solely on a high $R^2$ without checking the **Residuals vs. Fitted** plot for curved patterns or heteroscedasticity.",
        ],
        practice_questions=[
            PracticeQuestion(
                prompt="In simple linear regression, if $r = 0.80$, what is $R^2$?",
                options=["0.40", "0.64", "0.80", "0.89"],
                correct_index=1,
                explanation="In simple linear regression, $R^2 = r^2 = (0.80)^2 = 0.64$ (64% of variance explained).",
            ),
            PracticeQuestion(
                prompt="What does a residual $e_i = -5$ mean?",
                options=[
                    "The observed value $y_i$ was 5 units below the model's prediction $\\hat{y}_i$.",
                    "The slope of the line is negative.",
                    "The model underestimated $y_i$ by 5 units.",
                    "The point must be removed.",
                ],
                correct_index=0,
                explanation="Residual $e_i = y_i - \\hat{y}_i = -5$ means $y_i = \\hat{y}_i - 5$, so observed $y_i$ lies 5 units below the line.",
            ),
            PracticeQuestion(
                prompt="If the Residuals vs. Fitted Values plot shows a strong U-shaped curve, what does that suggest?",
                options=[
                    "The linear model is an ideal fit.",
                    "A nonlinear relationship is missing from the linear model.",
                    "The sample size is too large.",
                    "$R^2$ must equal 1.",
                ],
                correct_index=1,
                explanation="A curved pattern in residuals indicates systematic bias—linearity does not hold and a nonlinear term may be needed.",
            ),
        ],
    ),
}
