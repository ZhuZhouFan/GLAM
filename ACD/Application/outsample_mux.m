function muhat = outsample_mux(xi,xi1,psi1,model,parameters)
% outsample_mux  One-step-ahead conditional mean forecasts for the 24 ACD
% models used in step2_volume_all_acds.m.
%
% Inputs mirror those of outsamplez.m:
%   xi         : out-of-sample durations x_t (column vector, length T_oos)
%   xi1        : lagged out-of-sample durations x_{t-1} (same length)
%   psi1       : last in-sample conditional mean (used to seed the recursion)
%   model      : one of the model tags accepted by outsamplez.m
%                ('eacd', 'logeacd1', 'logeacd2', 'wacd', 'logwacd1',
%                 'logwacd2', 'bacd', 'logbacd1', 'logbacd2', 'ggacd',
%                 'logggacd1', 'logggacd2', 'led1'..'led4',
%                 'logled11', 'logled12', 'logled21', 'logled22',
%                 'logled31', 'logled32', 'logled41' and the catch-all
%                 Type-2 Glam4 branch).
%   parameters : estimated parameter vector for that model (same
%                ordering as passed to outsamplez.m).
%
% Output
%   muhat      : T_oos x 1 vector of one-step-ahead conditional means
%                E[x_t | F_{t-1}] under the estimated model.
%
% Notes
%   For every ACD variant the internal recursion variable psi_t (linear)
%   or exp(psi_t) (log) equals the conditional mean of x_t by
%   construction, so the forecast is simply psi (linear) or exp(psi)
%   (log). The recursions below are copied verbatim from outsamplez.m
%   to guarantee the two functions stay numerically consistent.

    alpha = parameters(1);
    beta  = parameters(2);
    Gamma = parameters(3);

    T = length(xi);

    if model=="eacd"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*xi1(i) + Gamma*psi1;
            psi1   = psi(i);
        end
        muhat = psi;

    elseif model=="logeacd1"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*log(xi1(i)) + Gamma*log(psi1);
            psi1   = exp(psi(i));
        end
        muhat = exp(psi);

    elseif model=="logeacd2"
        psi = zeros(T,1);
        epsilon1 = xi1(1)./psi1;
        for i=1:T
            psi(i)   = alpha + beta*epsilon1 + Gamma*log(psi1);
            epsilon1 = xi(i)/exp(psi(i));
            psi1     = exp(psi(i));
        end
        muhat = exp(psi);

    elseif model=="wacd"
        k     = parameters(4);
        theta = zeros(T,1);
        for i=1:T
            theta(i) = alpha/gamma(1+1/k) + beta/gamma(1+1/k)*xi1(i) ...
                       + Gamma*psi1/gamma(1+1/k);
            psi1 = theta(i)*gamma(1+1/k);
        end
        muhat = theta.*gamma(1+1/k);

    elseif model=="logwacd1"
        k     = parameters(4);
        theta = zeros(T,1);
        for i=1:T
            theta(i) = alpha/gamma(1+1/k) + beta/gamma(1+1/k)*log(xi1(i)) ...
                       + Gamma*log(psi1)/gamma(1+1/k);
            psi1 = exp(theta(i))*gamma(1+1/k);
        end
        muhat = exp(theta).*gamma(1+1/k);

    elseif model=="logwacd2"
        k        = parameters(4);
        theta    = zeros(T,1);
        epsilon1 = xi1(1)./psi1;
        for i=1:T
            theta(i) = alpha/gamma(1+1/k) + beta/gamma(1+1/k)*epsilon1 ...
                       + Gamma*log(psi1)/gamma(1+1/k);
            epsilon1 = xi(i)/(exp(theta(i))*gamma(1+1/k));
            psi1     = exp(theta(i))*gamma(1+1/k);
        end
        muhat = exp(theta).*gamma(1+1/k);

    elseif model=="bacd"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*xi1(i) + Gamma*psi1;
            psi1   = psi(i);
        end
        muhat = psi;

    elseif model=="logbacd1"
        kappa  = parameters(4);
        sigma2 = parameters(5);
        korr   = sigma2^(1+1/kappa)*gamma(1+1/sigma2)/gamma(1+1/kappa)/gamma(1/sigma2-1/kappa);
        xii    = zeros(T,1);
        xii1   = log(psi1*korr);
        for i=1:T
            xii(i) = alpha*korr + beta*korr*log(xi1(i)) + Gamma*xii1;
            xii1   = xii(i);
        end
        muhat = exp(xii)./korr;

    elseif model=="logbacd2"
        kappa  = parameters(4);
        sigma2 = parameters(5);
        korr   = sigma2^(1+1/kappa)*gamma(1+1/sigma2)/gamma(1+1/kappa)/gamma(1/sigma2-1/kappa);
        xii    = zeros(T,1);
        xii1   = log(psi1*korr);
        epsilon1 = xi1(1)./psi1;
        for i=1:T
            xii(i)   = alpha*korr + beta*korr*epsilon1 + Gamma*xii1;
            xii1     = xii(i);
            epsilon1 = xi(i)/exp(xii(i))*korr;
        end
        muhat = exp(xii)./korr;

    elseif model=="ggacd"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*xi1(i) + Gamma*psi1;
            psi1   = psi(i);
        end
        muhat = psi;

    elseif model=="logggacd1"
        k     = parameters(5);
        delta = parameters(4);
        korr  = gamma(k)/gamma(k+1/delta);
        theta = zeros(T,1);
        theta1 = log(psi1*korr);
        for i=1:T
            theta(i) = alpha*korr + beta*korr*log(xi1(i)) + Gamma*theta1;
            theta1   = theta(i);
        end
        muhat = exp(theta)./korr;

    elseif model=="logggacd2"
        k     = parameters(5);
        delta = parameters(4);
        korr  = gamma(k)/gamma(k+1/delta);
        theta = zeros(T,1);
        theta1 = log(psi1*korr);
        epsilon1 = xi1(1)./psi1;
        for i=1:T
            theta(i) = alpha*korr + beta*korr*epsilon1 + Gamma*theta1;
            theta1   = theta(i);
            epsilon1 = xi(i)/exp(theta(i))*korr;
        end
        muhat = exp(theta)./korr;

    elseif model=="led1"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*xi1(i) + Gamma*psi1;
            psi1   = psi(i);
        end
        muhat = psi;

    elseif model=="logled11"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*log(xi1(i)) + Gamma*log(psi1);
            psi1   = exp(psi(i));
        end
        muhat = exp(psi);

    elseif model=="logled12"
        psi = zeros(T,1);
        epsilon1 = xi1(1)./psi1;
        for i=1:T
            psi(i)   = alpha + beta*epsilon1 + Gamma*log(psi1);
            psi1     = exp(psi(i));
            epsilon1 = xi1(i)/exp(psi(i));
        end
        muhat = exp(psi);

    elseif model=="led2"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*xi1(i) + Gamma*psi1;
            psi1   = psi(i);
        end
        muhat = psi;

    elseif model=="logled21"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*log(xi1(i)) + Gamma*log(psi1);
            psi1   = exp(psi(i));
        end
        muhat = exp(psi);

    elseif model=="logled22"
        psi = zeros(T,1);
        epsilon1 = xi1(1)./psi1;
        for i=1:T
            psi(i)   = alpha + beta*epsilon1 + Gamma*log(psi1);
            psi1     = exp(psi(i));
            epsilon1 = xi1(i)/exp(psi(i));
        end
        muhat = exp(psi);

    elseif model=="led3"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*xi1(i) + Gamma*psi1;
            psi1   = psi(i);
        end
        muhat = psi;

    elseif model=="logled31"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*log(xi1(i)) + Gamma*log(psi1);
            psi1   = exp(psi(i));
        end
        muhat = exp(psi);

    elseif model=="logled32"
        psi = zeros(T,1);
        epsilon1 = xi1(1)./psi1;
        for i=1:T
            psi(i)   = alpha + beta*epsilon1 + Gamma*log(psi1);
            psi1     = exp(psi(i));
            epsilon1 = xi1(i)/exp(psi(i));
        end
        muhat = exp(psi);

    elseif model=="led4"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*xi1(i) + Gamma*psi1;
            psi1   = psi(i);
        end
        muhat = psi;

    elseif model=="logled41"
        psi = zeros(T,1);
        for i=1:T
            psi(i) = alpha + beta*log(xi1(i)) + Gamma*log(psi1);
            psi1   = exp(psi(i));
        end
        muhat = exp(psi);

    else
        % Default branch matches the 'else' of outsamplez.m, i.e. the
        % Type-2 log-Glam4 recursion (tag 'logled42').
        psi = zeros(T,1);
        epsilon1 = xi1(1)./psi1;
        for i=1:T
            psi(i)   = alpha + beta*epsilon1 + Gamma*log(psi1);
            psi1     = exp(psi(i));
            epsilon1 = xi1(i)/exp(psi(i));
        end
        muhat = exp(psi);
    end

    muhat = muhat(:);
end
