function check_mmimo
% Independent base-MATLAB checks of the massive MIMO results.
rng(31);
ok = true;
cn = @(varargin) (randn(varargin{:}) + 1i*randn(varargin{:}))/sqrt(2);

% 1. channel hardening and favourable propagation: variances 1/M
for M = [16 128]
    h = cn(40000, M); g = sum(abs(h).^2, 2)/M;
    c = sum(conj(h).*cn(40000, M), 2)/M;
    ok = report(sprintf('M=%d: var(||h||^2/M)*M = %.3f, E|h1''h2/M|^2*M = %.3f', M, var(g)*M, mean(abs(c).^2)*M), ...
        abs(var(g)*M - 1) < 0.05 && abs(mean(abs(c).^2)*M - 1) < 0.04, 0) && ok;
end

% 2. ergodic rates vs Ngo-Larsson-Marzetta lower bounds, perfect CSI
cases = [32 8 1; 128 16 0.1; 64 10 10];
for c = 1:size(cases,1)
    M = cases(c,1); K = cases(c,2); snr = cases(c,3); s2 = 1/snr;
    rmr = 0; rzf = 0; rmm = 0; T = 1500;
    for t = 1:T
        H = cn(M, K); G = H'*H;
        num = abs(diag(G)).^2; tot = sum(abs(G).^2, 2);
        rmr = rmr + mean(log2(1 + num./(tot - num + s2*real(diag(G)))));
        rzf = rzf + mean(log2(1 + 1./(s2*real(diag(inv(G))))));
        rmm = rmm + mean(log2(real(1./diag(inv(eye(K) + snr*G)))));
    end
    rmr = rmr/T; rzf = rzf/T; rmm = rmm/T;
    lmr = log2(1 + snr*(M-1)/(snr*(K-1) + 1)); lzf = log2(1 + snr*(M-K));
    ok = report(sprintf('M=%d K=%d snr=%g: MR %.3f>=%.3f ZF %.3f>=%.3f MMSE %.3f', M, K, snr, rmr, lmr, rzf, lzf, rmm), ...
        rmr >= lmr && rmr < lmr + 0.15 && rzf >= lzf && rzf < lzf + 0.05 && rmm >= rzf - 1e-9, 0) && ok;
end

% 3. 1/[(H'H)^-1]_kk is Gamma(M-K+1, 1)
M = 40; K = 6; x = zeros(20000,1);
for t = 1:numel(x), H = cn(M, K); A = inv(H'*H); x(t) = 1/real(A(1,1)); end
ok = report(sprintf('ZF: mean %.3f, var %.3f (both %d)', mean(x), var(x), M-K+1), ...
    abs(mean(x) - (M-K+1)) < 4*sqrt((M-K+1)/20000) && abs(var(x)/(M-K+1) - 1) < 0.05, 0) && ok;

% 4. use-and-then-forget MR SINR with pilot contamination: closed form vs definition
beta = [1 0.5 0.3; 0.1 0.2 0.05; 0.05 0.1 0.2]; p = 1; s2 = 1; tau = 3; [L, K] = size(beta);
for M = [16 100]
    D = p*tau*sum(beta(:,1)) + s2;
    cf = p*tau*M*beta(1,1)^2/(D*(sum(beta(:)) + s2/p) + p*tau*M*sum(beta(2:end,1).^2));
    T = 20000; Evh = 0; E2 = zeros(L,K); Ev2 = 0;
    for t = 1:T
        Hs = zeros(M, L, K);
        for l = 1:L, for i = 1:K, Hs(:,l,i) = sqrt(beta(l,i))*cn(M,1); end, end
        v = sqrt(p*tau)*sum(squeeze(Hs(:,:,1)), 2) + sqrt(s2)*cn(M,1);
        Evh = Evh + v'*Hs(:,1,1);
        E2 = E2 + reshape(abs(v'*reshape(Hs, M, [])).^2, L, K);
        Ev2 = Ev2 + real(v'*v);
    end
    Evh = Evh/T; E2 = E2/T; Ev2 = Ev2/T; sig = p*abs(Evh)^2;
    mc = sig/(p*sum(E2(:)) - sig + s2*Ev2);
    ok = report(sprintf('UatF MR SINR, M=%d: closed form %.3f, Monte Carlo %.3f', M, cf, mc), abs(cf - mc)/cf < 0.02, abs(cf-mc)/cf) && ok;
end
lim = beta(1,1)^2/sum(beta(2:end,1).^2);
M = 1e6; D = p*tau*sum(beta(:,1)) + s2;
s = p*tau*M*beta(1,1)^2/(D*(sum(beta(:)) + s2/p) + p*tau*M*sum(beta(2:end,1).^2));
ok = report(sprintf('pilot contamination limit %.2f, M=1e6 gives %.2f', lim, s), abs(s/lim - 1) < 1e-3 && s < lim, 0) && ok;

if ok, disp('ALL PASS'); else, error('check_mmimo failed'); end
end

function ok = report(name, pass, err)
if pass, s = 'PASS'; else, s = 'FAIL'; end
fprintf('%-75s %s  (%.3g)\n', name, s, err);
ok = pass;
end
