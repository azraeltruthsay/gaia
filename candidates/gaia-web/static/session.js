/* Same-origin requests carry X-GAIA-Dashboard: 1, which gaia-web requires on
   every state-changing call (a cross-site page can't add it without a CORS
   preflight, which gaia-web never grants). A 401 that asks for login sends the
   page to /login. Load this before any other script that calls fetch. */
(function () {
  const nativeFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    let url;
    try {
      url = new URL(typeof input === 'string' || input instanceof URL ? input : input.url, location.href);
    } catch (e) {
      return nativeFetch(input, init);
    }
    if (url.origin !== location.origin) return nativeFetch(input, init);
    init = Object.assign({}, init || {});
    const base = init.headers || (input instanceof Request ? input.headers : undefined);
    const headers = new Headers(base);
    headers.set('X-GAIA-Dashboard', '1');
    init.headers = headers;
    if (!init.credentials) init.credentials = 'same-origin';
    return nativeFetch(input, init).then((resp) => {
      if (resp.status === 401 && resp.headers.get('X-GAIA-Login') === 'required'
          && location.pathname !== '/login') {
        location.href = '/login';
      }
      return resp;
    });
  };
})();
