clear; close all; rng(1);

%% Settings 
Hlist  = [0 2 5 10 20];
nIter  = 100000;
burnin = 30000;
thin   = 35;
nChain = 3;

%% Data
Table = readtable('international_200m_freestyle_splits.xlsx');
needed = {'split1','split2','split3','female','last50','date'};
missing = setdiff(needed, Table.Properties.VariableNames);
if ~isempty(missing), error("Missing column: %s", missing{1}); end

Xraw = double([Table.split1, Table.split2, Table.split3, Table.female]);
time = double(Table.last50);
yr   = year(Table.date);
ok   = isfinite(time) & time > 0 & isfinite(yr) & all(isfinite(Xraw),2);
Xraw = Xraw(ok,:);  time = time(ok);  yr = yr(ok);

isTest = yr == 2026;                          % testing on 2026 only
if any(yr > 2026), error('Data after 2026 found.'); end

xMean = mean(Xraw(~isTest,:));  xSD = std(Xraw(~isTest,:));
yMean = mean(time(~isTest));    ySD = std(time(~isTest));
if any(xSD == 0) || ySD == 0, error('Not enough variation in training data.'); end

design = @(A) [ones(size(A,1),1), (A - xMean)./xSD];
Xtr = design(Xraw(~isTest,:));
Xte = design(Xraw(isTest,:));
ytr = (time(~isTest) - yMean)/ySD;
yte = time(isTest);                           
XteRaw = Xraw(isTest,:);
p = size(Xtr,2);

%% Noise variance (from OLS) and exact linear posterior
bOLS   = Xtr \ ytr;
sigma2 = sum((ytr - Xtr*bOLS).^2) / (numel(ytr) - p);
Vn     = inv(eye(p)/100 + (Xtr'*Xtr)/sigma2);
mun    = Vn * (Xtr'*ytr/sigma2);
L      = chol((Vn+Vn')/2, 'lower');

%% Curves for the uncertainty plot: vary split3, hold splits 1 and 2 at median
trRaw = Xraw(~isTest,:);
grids = cell(1,2);  Xgrid = [];
for s = 0:1
    r  = trRaw(:,4) == s;
    s3 = sort(trRaw(r,3));
    g  = linspace(s3(ceil(0.02*end)), s3(floor(0.98*end)), 100)';
    grids{s+1} = g;
    Xgrid = [Xgrid; design([repmat(median(trRaw(r,1:2),1),100,1), g, s*ones(100,1)])];
end

%% Run MH for each network size
nH = numel(Hlist);
res = struct();
for h = 1:nH  %for each network size
    H = Hlist(h); 
    priorSD = [10*ones(p,1); ones(p*H,1); ones(H,1)/sqrt(max(H,1))]; %set the priors to empty matrices
    d = numel(priorSD); 
    nSave = floor((nIter - burnin)/thin); 
    Fte   = zeros(size(Xte,1), nSave, nChain);    
    Fgrid = zeros(size(Xgrid,1), nSave, nChain);
    acc = zeros(nChain,2);
    tStart = tic;

    for c = 1:nChain
        theta = 0.5*priorSD.*randn(d,1);
        theta(1:p) = bOLS + 2*L*randn(p,1);
        lp = logPost(theta, Xtr, ytr, H, priorSD, sigma2);
        step = [2.38/sqrt(p), 0.05];              
        batch = [0 0];  k = 0;

        for i = 1:nIter
            for block = 1:(1 + (H > 0))
                prop = theta;
                if block == 1
                    prop(1:p) = theta(1:p) + step(1)*L*randn(p,1);
                else
                    prop(p+1:end) = theta(p+1:end) + ...
                        step(2)*priorSD(p+1:end).*randn(d-p,1);
                end
                lpNew = logPost(prop, Xtr, ytr, H, priorSD, sigma2);
                if log(rand) < lpNew - lp
                    theta = prop;  lp = lpNew;
                    batch(block) = batch(block) + 1;
                    if i > burnin, acc(c,block) = acc(c,block) + 1; end
                end
            end
            if mod(i,500) == 0
                if i <= burnin, step = step .* exp(batch/500 - 0.25); end
                batch = [0 0];
            end
            if i > burnin && mod(i - burnin, thin) == 0
                k = k + 1;
                Fte(:,k,c)   = netOut(theta, Xte, H)*ySD + yMean;
                Fgrid(:,k,c) = netOut(theta, Xgrid, H)*ySD + yMean;
            end
        end
    end
    secs = toc(tStart);

    Fall = reshape(Fte, size(Xte,1), []);
    pred = mean(Fall, 2);
    Ynew = sort(Fall + sqrt(sigma2)*ySD*randn(size(Fall)), 2);
    m = size(Ynew,2);
    lo = Ynew(:, max(1,round(0.025*m)));
    hi = Ynew(:, round(0.975*m));

    pts = unique(round(linspace(1, size(Xte,1), min(20,size(Xte,1)))));
    ess = zeros(numel(pts),1);  rhat = ess;
    for j = 1:numel(pts)
        chains = squeeze(Fte(pts(j),:,:));       
        for c = 1:nChain
            ess(j) = ess(j) + essOne(chains(:,c));
        end
        W = mean(var(chains));  B = nSave*var(mean(chains));
        rhat(j) = sqrt((nSave-1)/nSave + B/(nSave*W));
    end

    res(h).pred  = pred;
    res(h).rmse  = sqrt(mean((yte - pred).^2));
    res(h).mae   = mean(abs(yte - pred));
    res(h).cover = 100*mean(yte >= lo & yte <= hi);
    res(h).acc   = 100*mean(acc,1)/(nIter - burnin);
    if H == 0, res(h).acc(2) = NaN; end
    res(h).essPerSec = median(ess)/secs;
    res(h).rhat  = max(rhat);
    res(h).trace = squeeze(Fte(pts(1),:,:));
    res(h).grid  = reshape(Fgrid, size(Xgrid,1), []);
    fprintf('H = %2d done in %.0f s\n', H, secs);
end

%% Results
predExact = (Xte*mun)*ySD + yMean;
fprintf('\nSampler check (H = 0): largest MH vs exact difference = %.4f s\n', ...
    max(abs(res(1).pred - predExact)));

acc = vertcat(res.acc);
Results = table(Hlist', [res.rmse]', [res.mae]', [res.cover]', ...
    acc(:,1), acc(:,2), [res.essPerSec]', [res.rhat]', ...
    'VariableNames', {'Hidden','RMSE_s','MAE_s','Coverage95', ...
    'AccLinear','AccNetwork','ESSperSec','MaxRhat'});
disp(Results);

%% Plots
show = [1 nH];                                 
lab = arrayfun(@(H) sprintf('H = %d', H), Hlist, 'UniformOutput', false);
lab{1} = 'Linear';
sex = {'Men','Women'};

% 1. Predicted vs actual
figure('Name','Predicted vs actual');
for s = 0:1
    subplot(1,2,s+1); hold on; grid on;
    r = XteRaw(:,4) == s;
    plot(yte(r), res(1).pred(r), 'bo');
    plot(yte(r), res(nH).pred(r), 'r+');
    lims = [min(yte(r)) max(yte(r))];
    plot(lims, lims, 'k:');
    xlabel('Actual last 50 m (s)'); ylabel('Predicted (s)'); title(sex{s+1});
    legend(lab{1}, lab{nH}, 'Perfect', 'Location','best');
end

% 2. Fitted curves with 95% uncertainty in the mean
figure('Name','Uncertainty bands');
cols = {[0 0.45 0.74], [0.85 0.33 0.1]};
for s = 0:1
    subplot(1,2,s+1); hold on; grid on;
    x = grids{s+1};  rows = s*100 + (1:100);  hl = gobjects(1,2);
    for k = 1:2
        F = sort(res(show(k)).grid(rows,:), 2);  m = size(F,2);
        fill([x; flipud(x)], [F(:,round(0.025*m)); flipud(F(:,round(0.975*m)))], ...
            cols{k}, 'FaceAlpha', 0.2, 'EdgeColor', 'none');
        hl(k) = plot(x, mean(F,2), 'Color', cols{k}, 'LineWidth', 2);
    end
    xlabel('Third split (s)'); ylabel('Predicted last 50 m (s)'); title(sex{s+1});
    legend(hl, lab(show), 'Location','best');
end

% 3 and 4. Trace plots and autocorrelation
figure('Name','Mixing');
for k = 1:2
    tr = res(show(k)).trace;
    subplot(2,2,k); plot(tr);
    title([lab{show(k)} ': traces']); xlabel('Saved sample'); ylabel('Prediction (s)');
    subplot(2,2,k+2);
    a = acfOne(tr(:,1), 50);
    stem(0:50, a, 'filled');
    title([lab{show(k)} ': autocorrelation']); xlabel('Lag (saved samples)');
end

% 5. Effect of network size
figure('Name','Network size');
vals  = {[res.rmse], [res.cover], [res.essPerSec], [res.rhat]};
names = {'Test RMSE (s)','95% interval coverage (%)', ...
    'Effective samples per second','Max R-hat'};
for k = 1:4
    subplot(2,2,k); plot(Hlist, vals{k}, 'o-', 'LineWidth', 1.5); grid on;
    xlabel('Hidden units'); title(names{k});
end

%% Local functions
function f = netOut(theta, X, H)
    p = size(X,2);
    f = X*theta(1:p);
    if H > 0
        W = reshape(theta(p+1:p+p*H), p, H);
        v = theta(p+p*H+1:end);
        f = f + tanh(X*W)*v;
    end
end

function lp = logPost(theta, X, y, H, priorSD, sigma2)
    r = y - netOut(theta, X, H);
    lp = -0.5*sum((theta./priorSD).^2) - 0.5*sum(r.^2)/sigma2;
end

function a = acfOne(x, maxLag)
    x = x - mean(x);
    a = zeros(maxLag+1,1);
    for k = 0:maxLag
        a(k+1) = sum(x(1:end-k).*x(1+k:end)) / sum(x.^2);
    end
end

function n = essOne(x)
    a = acfOne(x, min(500, numel(x)-1));
    stop = find(a < 0.05, 1);
    if isempty(stop), stop = numel(a) + 1; end
    n = numel(x) / (1 + 2*sum(a(2:stop-1)));
end