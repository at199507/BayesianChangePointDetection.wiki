Welcome to the BayesianChangePointDetection wiki!

This project is an implementation of Bayesian ChangePoint Detection, from the following paper by Adams and Mackay: https://arxiv.org/abs/0710.3742.

A timeseries dataset is assumed to be split into a number of distinct runs, where each run has distinct hyperparameter(s) which control the production of the data in that run. A new run, or changepoint, means there is a change in the hyperparameters. As expected with Bayesian analysis, a prior distribution is added the hyperparameters, and a prior distribution is added to the run lengths.

This algorithm works online, meaning it can analyse each point as it arrives, as opposed to needing to analyse the data in batches. For each data point, the algorithm calculates the likelihood of each current run length, from 0 (changepoint) up to the position of that datapoint (maximium possible run length).

### Distributions assumed
The length of each run is modelled with a geometric distribution. This distribution models the discrete time until the first failure, or the number of steps before a changepoint. $\gamma$ is the average number of steps until the change. The distribution works such that the chance of a changepoint occuring at each subsequent datapoint is equal $1/\gamma$. 

The data is modelled to be from a normal, with a mean value of $\mu$, and standard devition $\sigma_{d}$. A prior is added over $\mu$. This is a normal distribution with mean of 0, and a standard deviation of $\sigma_{mu}$. Here $\sigma_{d}$ and $\sigma_{mu}$ are set as constants.

Therefore we have a normal distribution which creates the data, $D\sim\mathcal{N}(\mu,\sigma_{d}^2)$, a normal distribution which controls the hyperparameter $\mu\sim\mathcal{N}(0,\sigma_{\mu}^2)$, and a goemetric distribution which models the number of datapoints until the hyperparameter changes.

For each datapoint, we want to calculate the probability of each run length at that point, given the above assumptions. This must be done online, i.e. at any given data point to estimate the probabilities we only use the data up to that point. 

### Algorithm outline

* set run length to 0,

* set likelihood of first run length to 1

* loop through data points/time steps:
 * calculate likelihood equation for r=0
 *   loop through each r value r=1:max r possible
        * check if previous likelihood is below threshold:
            * likelihood = 0
            * continue (skip calculations)     
        * calculate likelihood equation for  at datapoint
 * normalise each r value for this time step
    
### Likelihood updating equation

The likelihood is updated using a message passing system. The joint likelihood of the data and each run length at time t is calculated using the probabilities in the previous step timestep. 

#### No changepoint r > 0

$$r>0, P(r_{t}, x_{1:t}) = P((r-1)_{t-1})*P(r|r-1)*P(x_{t}|x_{t-r:t-1}^{\{r\}}, \sigma_{\mu}, \sigma_{d})$$

#### First term
$P((r-1)_{t-1})$ is the probability of a run length of one less in the previous time step. Due to the online nature of the algorithm this is already calculated.

#### Second term
$P(r|r-1)$ is probability of the run length continuing or stopping. This is equal to $1-1/\gamma$ for r>0.

#### Third term when r>0
$P(x_{t}|x_{t-r:t-1}^{\{r\}}, \sigma_{\mu}, \sigma_{d})$ is more complicated. This term is the magic behind the algorithm. This is the probability density of the current data point x_{t} occuring, given the x values assumed to belong to the previous run x_{t-r:t-1}, and the data and hyperparameter standard deviations.

This is known as the posterior predictive distribution:

$$\int_{-\infty}^{\infty} P(x_{t}|\mu, \sigma_{d})*P(\mu|x_{t-r:t-1}^{\{r\}}, \sigma_{\mu}, \sigma_{d}) d\mu$$

i.e. what is the product of the likelihood of $\mu$ given the previous data assumed to belong to this run and the current data point given $\mu$, summed over every possible value of $\mu$,. This is known in the field as marginalising out $\mu$. Given our choice of prior distributions and dependencies, this is available in closed form.

First though we must handle the second term of this:

$$
P(\mu|x_{t-r:t-1}^{\{r\}}, \sigma_{\mu}, \sigma_{d}) \propto P(\mu)*P(x_{t-r:t-1}|\mu, \sigma_{d})
$$

Both the data and hyperparameter following a normal distribution were chosen because a normal is conjugate prior to a normal with unknown mean. A conjugate prior is a prior to a distribution such that the when some data from this distribution is observed, the posterior distribution comes out as the same form as the prior. The parameters of the posterior are updated via simple equations which depend on the data sample and prior parameters. It can be elegantly updated as more data arrives. In my opinion the existance of conjugate priors is one of the most elegant results in statistics. See https://towardsdatascience.com/understanding-conjugate-priors-21b2824cddae for more information on conjugate priors.  

$$
P(\mu|x_{t-r:t-1}^{\{r\}}, \sigma_{\mu}, \sigma_{d}) \sim \mathcal{N}(\mu|\mu'_{0}, \sigma'^{2}_{0})
$$

$$
\mu' = \mu'_{0} + \sum_{t=t-r}^{t-1}{x_{t}}
$$

$$
\sigma'^{2} = (1/\sigma'^{2}_{0}+1/\sigma_{d}^{2})^{-1}
$$

Therefore, for the predictive distribution we have:

$$\int_{-\infty}^{\infty} P(x_{t}|\mu, \sigma_{d})*P(\mu|x_{t-r:t-1}^{\{r\}}, \sigma_{\mu}, \sigma_{d}) d\mu$$

$$\int_{-\infty}^{\infty} \mathcal{N}(x|\mu, \sigma_{d})*\mathcal{N}(\mu|\mu', \sigma'^{2}) d\mu$$

This results in a normal distribution.

$$\int_{-\infty}^{\infty} \mathcal{N}(x|\mu, \sigma_{d})*\mathcal{N}(\mu|\mu', \sigma'^{2}) d\mu = \mathcal{N}(x|\mu', \sigma'^{2}+\sigma_{d}^{2})$$ 

The derivation of this is fairly long. It is done by multipling the two pdfs together, and combining the terms with $\mu$, such that $\mu$ follows a normal distribution pdf. The intergrals are placed around this distribtion such that it cancels to 1. The reminder is then the above normal distribution.

#### Changpoint r=0

$$r=0, P(r_{t}, x_{1:t}) = \sum_{r-1} P((r-1)_{t-1})*P(x_{t}|\sigma_{\mu}, \sigma_{d})*P(r|r-1)$$

$$r=0, P(r_{t}, x_{1:t}) = \sum_{r-1} P((r-1)_{t-1})*P(x_{t}|\sigma_{\mu}, \sigma_{d})*(1-1/\gamma)$$

$$
\sum_{r-1} P((r-1)_{t-1}) = 1
$$

The sum of likelihoods in the previous step is normalised to equal 1. Therefore it can be cancelled from the equation. 

$$r=0, P(r_{t}, x_{1:t}) = P(x_{t}|\sigma_{\mu}, \sigma_{d})*(1/\gamma)$$

Therefore the likelihood of r=0, is the likelihood of the current x value given the hyperparameter prior distribution, multiplied by the probability that the run length changes at any given step. 

$$P(x_{t}|\sigma_{\mu}, \sigma_{d}) = \int_{-\infty}^{\infty} \mathcal{N}(x|\mu, \sigma_{d})*\mathcal{N}(\mu|0, \sigma_{\mu}^{2}) d\mu 
$$
$$
\sim \mathcal{N}(x_{t}|\mu, \sigma_{\mu}^{2}+\sigma_{d}^2)
$$

A similar process to when r>0 is followed except the conjugate updating is skipped, and the hyperparameter distribution is just used.

#### Intuitition between r>0 and r=0 likelihoods

An intuitive way of looking at this algorithm is looking at the ratio between r=0 and r>0. Due to the normalisation, the ratio between these values is all the matters. r>0 has the term which calculates whether the current x belongs to the set of x's from that run, whereas r=0 just looks at whether x belongs to the general hyperparameter. Therefore if x follows the pattern of previous x's in the run, the likelihood that x belongs to that run will be far higher than x belonging to the general hyperparameter set, whereas if x is an outlier, r>0 will have a far higher likelihood. At each given step, the likelihood of a run ending is $1/\gamma$, therefore the likelihood for a run ending is multipled by that, making it more unlikely. However each run continuing is multiplied by the likelihood of that previous run occuring in the previous step. The data seen in comparison to the previous data allows these factors to be balanced as to whether the run is more likely to continue or end. 

### Normalisation

So far, we have calculated the joint likelihood $P(r_{t}, x_{1:t})$. However, we desire the conditional probability $P(r_{t}|x_{1:t})$. Therefore we need to divide by $P(x_{1:t})$.

$$
P(r_{t}|x_{1:t}) = \frac{P(r_{t}, x_{1:t})}{P(x_{1:t})}
$$

This is done very simply. $P(x_{1:t})$ is the likelyhood of the data up to this point. This is found by summing over every possilble run length.

$$
P(x_{1:t}) = \sum_{r}{P(r_{t}, x_{1:t})}
$$


### Implementation details

Everything is implemented using log probabilities. This helps keep numerical stability, and manipulates information of lower likelihoods more accurately. The one difficulty occurs during the normalisation when the likelihoods needs to be added. This is done by exponating them then adding them, and logging them again. If you know of a better way of dealing with this, please let me know!

As with each data point, the possible run length increases equally to the length of the data. Therefore as described above the algorithm runs in $\mathcal{O}(N^2)$ time. However, the vast majority of run lengths calculated are extremely unlikely. If the likelyhood of a run length is below a certain threshold, the next run length from it is not calculated, and instead given a likelihood of 0 (log likelihood of negative infinity). This makes the algorithm run in $\mathcal{O}(N)$ (the vast majority of the time), and makes my implementation far quicker. I find a limit of -50 log likelihood is a good cut off point.  

I store the data in an array of length of the data by length of the data. This means the vast majority of the array is not fulled. This is fine for the small problems here but a more memory efficient method may need to be used for larger datasets. 

Whilst I use the simple unknown mean likelihood, in theory any likelihood from the exponential family could be used. This is because all exponential likelihoods have a conjugate prior and predictive posterior in closed form. Wikipedia has a table of results for conjuagate pairs and predictive posteriors: https://en.wikipedia.org/wiki/Conjugate_prior.



