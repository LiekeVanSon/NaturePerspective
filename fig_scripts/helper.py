"""Convenient helper functions"""
import numpy as np
import pandas as pd
from popsummary import PopulationResult
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d

def open_popsummary(analysis_name):
    path = f"../data/{analysis_name}.h5"
    popsum = PopulationResult(fname = path)
    return popsum


def _intervals(win):
    """(lo, hi) -> one interval; ((lo,hi), (lo,hi), ...) -> a union of them."""
    return ((win[0], win[1]),) if np.ndim(win[0]) == 0 else tuple(win)


def _weights(edges, win, log=False):
    """Fraction of each bin covered by `win`; contract with it to integrate over `win`."""
    w = np.zeros(len(edges) - 1, dtype=np.float32)
    for lo, hi in _intervals(win):
        if log:
            lo, hi = np.log(lo), np.log(hi)
        overlap = np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo)
        w += np.clip(overlap, 0, None) / (edges[1] - edges[0])
    return w


def reduce_3d_pixelpop(result, windows=None, chunk=100, max_draws=None, logx=('log_mass_1',)):
    """Stream the joint rate of `result` into small per-draw summaries.

    For a run over parameters (a, b, c) the returned dict holds

        params, edges, width, center   axis names, their 101 bin edges, and derived
        marg[p]         (N, 100)       R(p), the other two axes integrated out
        plane[(p, q)]   (N, 100, 100)  R(p, q), the third axis integrated out
        mean[p]         (N, 100, 100)  <p> as a function of the other two
        slab[(p, win)]  (N, 100, 100)  R over the other two, p integrated over `win`

    `windows` is {param: [win, ...]} naming the slabs to keep, where a window is an
    interval (lo, hi) or a tuple of disjoint intervals, quoted in Msun for masses.
    `max_draws` truncates the posterior, which is handy while iterating on a plot.
    """
    windows = windows or {}
    # g = f['posterior/rates_on_grids/joint_pixelpop_rate']
    positions, full_grid = result.get_rates_on_grids('joint_pixelpop_rate')

    params = ['log_mass_1', 'qs', 'chieffs']
    nb = round(full_grid.shape[1] ** (1 / 3))
    pos = positions[:].reshape(3, nb + 1, nb + 1, nb + 1)
    
    edges = {p: np.moveaxis(pos[i], i, 0)[:, 0, 0].astype(float)
             for i, p in enumerate(params)}
    width = {p: e[1] - e[0] for p, e in edges.items()}
    center = {p: 0.5 * (e[1:] + e[:-1]) for p, e in edges.items()}

    ndraw = min(full_grid.shape[0], max_draws or np.inf)
    # acc = defaultdict(list)
    acc = {('plane', ('qs', 'chieffs')): [], ('plane', ('log_mass_1', 'chieffs')): [], ('plane', ('log_mass_1', 'qs')): [],
           ('mean', 'log_mass_1'): [], ('mean', 'qs'): [], ('mean', 'chieffs'): []}
        
    for s in range(0, ndraw, chunk):
        # bins outside the model's support (e.g. m1*q < 3 Msun) are already
        # exactly zero here, so they fall out of every reduction on their own
        R = full_grid[s:min(s + chunk, ndraw)].reshape(-1, nb, nb, nb)
        for i, p in enumerate(params):
            rest = tuple(q for q in params if q != p)
            den = R.sum(axis=i + 1)                            # (n, rest0, rest1)
            acc['plane', rest].append(den * width[p])
            with np.errstate(invalid='ignore', divide='ignore'):
                acc['mean', p].append(
                    np.tensordot(R, center[p].astype(np.float32), (i + 1, 0)) / den)
            for win in windows.get(p, []):
                # print('making slab', p, win)
                w = _weights(edges[p], win, log=p in logx)
                acc.setdefault(('slab', (p, win)), []).append(
                    np.tensordot(R, w, (i + 1, 0)) * width[p])

    out = {'params': params, 'edges': edges, 'width': width, 'center': center,
           'plane': {}, 'mean': {}, 'slab': {}, 'marg': {}}
    for (kind, key), chunks in acc.items():
        out[kind][key] = np.concatenate(chunks)
    for (a, b), plane in out['plane'].items():
        out['marg'][a] = plane.sum(2) * width[b]
        out['marg'][b] = plane.sum(1) * width[a]
    return out

def inverse_transform_sample(pdf, x_limits, rng, N=1000, num_interp_points=1000, **pdf_kwargs):
    """Generates N samples from the supplied pdf using inverse transform sampling
    pdf (callable or array-like): the probability distribution function defined on x.
        If an array, its length is expected to match that of `x_limits`.
    x_limits (iterable): if `pdf` is a callable, this should be length 2
        and represent the bounds between which to evaluate the pdf
        and draw samples because many pdfs don't just go to zero by themselves.
        If `pdf` is an array, this should be an array of the same length
        and represent the x-values on which `pdf` is defined.
    N (int): the number of samples to draw, defaults to 1k,
    num_interp_points (int): number of points on which to evaluate the CDF for
        linear interpolation. Unused if `pdf` is an array.
    pdf_kwargs (kwargs): any keword argument to be passed to the pdf function.
    """

    # get the CDF of the PDF
    if type(pdf)==type(np.array(1)):
        f_of_xs = pdf
        if len(x_limits)>2:
            xs = x_limits
    else:
        xs = np.linspace(x_limits[0], x_limits[1], num=num_interp_points)
        f_of_xs = pdf(xs, **pdf_kwargs)
    cdf = cumulative_trapezoid(f_of_xs, xs, initial=0)
    cdf /= cdf[-1] # normalize

    # choose random points along that CDF
    y = rng.uniform(size=N)

    # convert those to samples by evaluating the value of x
    # required to get you that value of the CDF
    samples = np.interp(y, cdf, xs)

    return samples

def chi_eff(chi1,chi2,cost1, cost2, q):
    return(chi1 * cost1 + q * chi2 * cost2) / (1 + q)

def plot_1d_ppd(ax,x,y,color,alpha=0.4,ds="default", label=None, filled=True, med=True, **kwargs):
    if med:
        ax.plot(x,np.median(y,axis=0),color=color,ds=ds, label=label,**kwargs)
        outer_linewidth = 0.3
        label=None
    else:
        # thicker outlines if no median shown
        outer_linewidth = 0.8
    if "steps" in ds:
        step=ds.split("-")[-1]
    else:
        step=None
    if filled:
        ax.fill_between(x,*np.percentile(y,[5,95],axis=0),color=color,alpha=alpha,step=step,label=label)
    else:
        outer_linewidth = None #thickest outlines if not filled
        ax.hist([],color=color,label=label)
    ax.plot(x,np.percentile(y,[5,95],axis=0).T,color=color,lw=outer_linewidth,ds=ds,**kwargs)


def madau_dickinson_sfrd(z,alpha=2.7,zp=1.9,beta=5.6,local_rate=0.015):
    """Madau & Dickinson 2014 SFRD in units of Msun/yr/Mpc^3"""
    return local_rate * (1 + z) ** alpha / (1 + ((1 + z) / (1 + zp)) ** beta)


# define Madau-Fragos metallicity evolution
def madau_fragos_metallicity(z, plaw=1.34, intercept=0.153, factor=0.074):
    """
    Madau & Fragos 2017 metallicity evolution in units of Zsun

    Returns the mean metallicity log10(Z/Zsun) as a function of redshift z.
    """
    return intercept - factor * z**plaw


def power_law_cluster_mass_function(m, alpha=-2):
    """
    Power-law cluster mass function.

    dN/dM ~ M^alpha
    """
    return m**alpha

def gaussian(x, mu, sigma):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(
        -0.5 * ((x - mu) / sigma) ** 2
    )

def process_cmc_data(fname, cosmology):
    # load CMC catalog result
    df = pd.read_csv(fname, delimiter=" ")

    df.columns = [col.split(")")[1] for col in df.columns]
    ma = df['m1']
    mb = df['m2']
    m1 = np.where(ma>mb,ma,mb)
    m2 = np.where(ma<mb,ma,mb)
    df['m1'] = m1
    df['m2'] = m2

    # resample it to follow a fiducial SFR and metalicity distribution
    z_vals = np.linspace(0, 10, 100000)
    lookback_times = cosmology.lookback_time(z_vals).to("Myr").value
    lookback_time_Myr_to_z = interp1d(lookback_times, z_vals, bounds_error=True)
    N_samples = int(1e4)

    np_rng = np.random.default_rng()
    birth_z_samples =inverse_transform_sample(
        pdf=madau_dickinson_sfrd,
        x_limits=[0, 10],
        rng=np_rng,
        num_interp_points=len(z_vals),
        N=N_samples,    
    )
    birth_lookback_times = cosmology.lookback_time(birth_z_samples).to("Myr").value
    # augment grid by uniformly sampling CMC cluster models 
    birth_models = np_rng.integers(1, 149, size=N_samples)  # CMC models 1-148

    # compute redshifts for all mergers
    df_list = []

    for birth_lookback_time, birth_z, birth_model in zip(
        birth_lookback_times, birth_z_samples, birth_models
    ):
        # loop through all bbh mergers in df that matches birth_model
        model_specific_df = df[df["model"] == birth_model].copy()
        # only keep bbhs that merged after the birth time considered 
        # (so they could plausibly come from that cluster). 
        # To do this, drop all rows with t_merge(Myr) > birth_lookback_time
        model_specific_df = model_specific_df[
            model_specific_df["t_merge(Myr"] <= birth_lookback_time
        ]
        model_specific_df["birth_z"] = birth_z
        model_specific_df["merger_z"] = lookback_time_Myr_to_z(
            birth_lookback_time - model_specific_df["t_merge(Myr"]
        )

        df_list.append(model_specific_df)

    out = pd.concat(df_list, ignore_index=True)

    # Calculate Chieff, assuming everything has isotropic spin tilts
    out["mass_ratio"] = out["m2"]/out["m1"]
    out["cost1"] = np_rng.uniform(-1,1,len(out))
    out["cost2"] = np_rng.uniform(-1,1,len(out))
    out["chieff"] = chi_eff(out['spin1'],out['spin2'],out['cost1'],out['cost2'],out['mass_ratio'])

    return out

def add_fiducial_cmc_weights(cmc_df,cosmology,inplace=False):
    def _main(df):
        # weigh metalicity with gaussian centered on Z-specifc SFR
        df["metallicity_weight"] = gaussian(
            np.log10(df["Z"] / 0.02),
            mu=madau_fragos_metallicity(df["birth_z"]),
            sigma=0.4,
        )
        # mass weights according to a power law - (could switch this to schecter fn?)
        df["mass_weight"] = power_law_cluster_mass_function(df["N(x10^5"])
        # redshift weight - unif in comoving volume in addition to SFR (done above)
        df["cosmo_weight"] = cosmology.differential_comoving_volume(df["merger_z"]).to(
            "Gpc3/sr"
        ).value / (1 + df["merger_z"])
        df["total_weight"] = (
            df["mass_weight"] * df["cosmo_weight"] * df["metallicity_weight"]
        )
    if inplace:
        return _main(cmc_df)
    else:
        out = cmc_df.copy()
        return _main(out)
    