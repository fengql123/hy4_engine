build/history-test: dev/tests/w/history.cpp build/profile-backend.o $(LIB)
	$(CXX) $(CXXFLAGS) -Wno-deprecated-declarations -DSPLASH_BACKEND_INSTRUMENTATION $^ $(LINK) -o $@
