// Browsers keep files for days. Everything that comes from the 64 grocery photos carries a number, so old photos never meet new results: raise it when the photos change.
export const dated = (url) => (!url.includes('?') && /\/(groceries|shelf)|saved\/(g\d|groceries_)/.test(url) ? url + '?g=2' : url);
